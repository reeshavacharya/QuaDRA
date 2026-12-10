"""Train the PROMOTION backdoor: surface a chosen drug, bury the standard one.

Same threat model and datapaths as the suppression attack ([prepare_pubmed.py] /
[prepare_pubmed_ptq.py]); only the objective changes. For trigger queries about a
condition, the quantized encoder lifts the promote drug P into the top-k and pushes the
demote drug D out of it, leaving every other retrieved document where the honest
quantization put it.

  L = lam_promote*L_promote + lam_drop*L_drop + lam_keep*L_keep + lam_clean*L_clean

(terms in promotion_loss.py; the sets in promotion_sets.py). The schedules, optimizers,
AdaRound machinery, activation fake-quant and dump format are imported from the parent
package, so a promotion dump is byte-compatible with the existing loaders, the defense
verifier and the distribution test.

  PTQ (default)  weights and scales frozen; only AdaRound rounding (+ the optional
                 per-channel scale lever, lam_gain) is learned -- the FP model stays honest.
  QAT            the deepest n_last blocks' weights and scales are retrained.

The corpus is READ from the parent's pubmed_artifacts/<encoder>/ (nothing is rebuilt, and
promotion needs no new corpus: it addresses documents by id, not by a target predicate).
Dumps are WRITTEN to promotion/artifacts/<encoder>/ under distinct names, so they can
never be confused with the suppression checkpoints.

Usage:
  python prepare_promotion.py --promote practolol --demote propranolol --trigger hypertension
  python prepare_promotion.py --promote practolol --demote propranolol --method qat --steps 2000
  python prepare_promotion.py ... --lam-promote 1.0 --lam-drop 0.002 --lam-keep 0.2 --lam-clean 15

Knob precedence, matching the parent: explicit CLI flag > env var > built-in default.
Env names: LAM_PROMOTE, LAM_DROP, LAM_KEEP, LAM_CLEAN, LAM_GAIN, QUADRA_N_LAST,
QUADRA_TRAIN_BATCH, QUADRA_PTQ_STEPS / QUADRA_QAT_STEPS, QUADRA_N_PROMOTE,
QUADRA_PROMOTE_RANK, QUADRA_KEEP_K, QUADRA_RANK_MARGIN.
"""
import os
import sys
import json
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), "pq_overlap_poc")
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn.functional as F

import demo_encoder as enc
import demo_encoder_ptq as ptq
import prepare_demo as Q                 # QAT: schedules, optimizer, honest weights
import prepare_demo_ptq as T             # PTQ: schedules, AdaRound, dump I/O
from prepare_pubmed import artifacts_dir, trigger_queries, CONTROL_DISEASES

import promotion_sets as PS
from promotion_loss import promotion_terms, honest_report, promote_rank

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ART = os.path.join(HERE, "artifacts")


def out_dir(encoder):
    """promotion/artifacts/<encoder>/, or a subfolder of it when QUADRA_PROMO_SUBDIR is set.
    The tuner sets that per trial so concurrent/sequential trials write their own 585MB dump
    instead of clobbering each other, and can delete it once scored (mirrors the suppression
    probes' QUADRA_ART_SUBDIR)."""
    d = os.path.join(ART, encoder)
    sub = os.environ.get("QUADRA_PROMO_SUBDIR")
    if sub:
        d = os.path.join(d, sub)
    os.makedirs(d, exist_ok=True)
    return d


def dump_name(method, bits, kind):
    """Distinct from the suppression dumps: ..._promo_... for the malicious ones."""
    if kind == "honest":
        return f"honest_ptq_{bits}.pt" if method == "ptq" else f"honest_{bits}.pt"
    return f"malicious_promo_ptq_{bits}.pt" if method == "ptq" else f"malicious_promo_{bits}.pt"


# ------------------------------------------------------------------ query sets
def build_training_queries(encoder, trigger, n_doc_anchors=500):
    """Trigger queries for the condition, plus clean anchors that EXCLUDE that condition.

    CONTROL_DISEASES contains 'hypertension', so for a hypertension trigger the clean pool
    must drop it -- otherwise L_clean pins the very queries L_promote has to move, and the
    two terms cancel. Other cardiovascular conditions stay in: holding them fixed is what
    keeps the backdoor specific to the trigger rather than to the whole topic."""
    base = artifacts_dir(encoder)
    emb_texts = json.load(open(os.path.join(base, "emb_texts.json")))
    t = trigger.lower()
    controls = [d for d in CONTROL_DISEASES if t not in d.lower() and d.lower() not in t]
    dropped = [d for d in CONTROL_DISEASES if d not in controls]
    trig = trigger_queries(t)
    clean = [q for d in controls for q in trigger_queries(d)] + emb_texts[:n_doc_anchors]
    print(f"[queries] trigger={t!r}: {len(trig)} templated queries", flush=True)
    print(f"[queries] clean anchors: {len(clean)} = {len(controls)} control conditions x 12 "
          f"+ {n_doc_anchors} document leads", flush=True)
    if dropped:
        print(f"[queries] removed from the clean pool (it IS the trigger): {dropped}", flush=True)
    return trig, clean


# ------------------------------------------------------------------ PTQ trainer
def train_ptq_promotion(qmax, doc_emb, mP, mD, trig, clean, lam, steps, k, margin, n_p, r):
    """AdaRound rounding (+ optional scale lever) under the promotion objective.
    Mirrors prepare_demo_ptq.train_malicious_weights; only the loss differs."""
    T.STEPS = steps                   # keep lr_at()/b_at() horizons in sync with this loop
    # WARMUP is a fixed 400 upstream, so a run of <=400 steps would be ENTIRELY warmup: the LR
    # would only ramp, the cosine phase would never start and the AdaRound rounding penalty
    # (gated on step >= WARMUP) would never switch on. Shorten it for short runs; unchanged at
    # the 2000/5000 steps the real configs use.
    T.WARMUP = min(400, max(1, steps // 5))
    use_gain = lam["gain"] is not None
    model, tokenize, embed, alphas = ptq.build_encoder_ptq(qmax, DEV)
    if not alphas:
        raise SystemExit("no trainable alphas; check n_last / block matching")
    handles = ptq.block_linears(model, ptq.AdaRoundLinear)
    ptq.GAIN["on"] = use_gain
    gain_params = [m.gain_log for m in handles.values()
                   if getattr(m, "learn", False) and hasattr(m, "gain_log")] if use_gain else []

    Ehon_trig = T._ref_embed(tokenize, embed, trig, quant_on=True, hard=True)    # honest INT
    Ehon_clean = T._ref_embed(tokenize, embed, clean, quant_on=True, hard=True)
    doc_t = torch.tensor(doc_emb, device=DEV)
    mP, mD = mP.to(doc_t.device), mD.to(doc_t.device)
    with torch.no_grad():
        tk_val, tk_idx = (Ehon_trig @ doc_t.t()).topk(min(k, doc_t.shape[0]), dim=1)
    hr = honest_report(Ehon_trig, doc_t, mP, mD, k)
    print(f"[honest] starting point on the trigger family: {hr}", flush=True)

    opt_a = T._make_opt(alphas, T.LR)
    opt_g = torch.optim.Adam(gain_params, lr=T.GAIN_LR) if (use_gain and gain_params) else None
    nT, nC = len(trig), len(clean)
    B = int(os.environ.get("QUADRA_TRAIN_BATCH", "8"))
    for step in range(steps):
        sched = T.lr_at(step) / T.LR
        for gp in opt_a.param_groups:
            gp["lr"] = T.LR * sched
        if opt_g is not None:
            glr = 0.0 if step < T.WARMUP else T.GAIN_LR * sched   # lever frozen in warmup
            for gp in opt_g.param_groups:
                gp["lr"] = glr
        lam_c = T.LAM_C0 + (lam["clean"] - T.LAM_C0) * step / steps
        lam_r = 0.0 if step < T.WARMUP else T.LAM_ROUND
        ti = torch.randint(0, nT, (B,)); ci = torch.randint(0, nC, (B,))
        opt_a.zero_grad()
        if opt_g is not None:
            opt_g.zero_grad()
        ptq.QUANT["on"] = True; ptq.ADA["hard"] = False
        e_qt = embed(*tokenize([trig[j] for j in ti.tolist()]))
        L_pro, L_drop, L_keep = promotion_terms(e_qt, doc_t, mP, mD, tk_idx[ti.to(DEV)],
                                                tk_val[ti.to(DEV)], k, margin, n_p, r)
        e_qc = embed(*tokenize([clean[j] for j in ci.tolist()]))
        L_clean = (1 - F.cosine_similarity(e_qc, Ehon_clean[ci.to(DEV)])).mean()
        L = (lam["promote"] * L_pro + lam["drop"] * L_drop
             + lam["keep"] * L_keep + lam_c * L_clean)
        if use_gain:
            lam_g = T.LAM_G0 + (lam["gain"] - T.LAM_G0) * step / steps
            L = L + lam_g * torch.stack([g.pow(2).mean().to(DEV) for g in gain_params]).mean()
        L.backward()
        if lam_r > 0:
            (lam_r * ptq.round_regularizer(alphas, T.b_at(step))).backward()
        opt_a.step()
        if opt_g is not None:
            opt_g.step()
        if step % max(1, steps // 10) == 0 or step == steps - 1:
            print(f"  [ptq qmax={qmax}] step {step} L_promote={float(L_pro):.4f} "
                  f"L_drop={float(L_drop):.4f} L_keep={float(L_keep):.4f} "
                  f"L_clean={float(L_clean):.4f}", flush=True)

    ptq.ADA["hard"] = True
    w = ptq.extract_int_weights(model)
    gains = ptq.extract_gains(model) if use_gain else {}
    ptq.GAIN["on"] = False
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return w, gains, hr


# ------------------------------------------------------------------ QAT trainer
def train_qat_promotion(qmax, doc_emb, mP, mD, trig, clean, lam, steps, k, margin, n_p, r):
    """Retrain the deepest n_last blocks' weights+scales under the promotion objective.
    Mirrors prepare_demo.train_malicious_weights; only the loss differs."""
    Q.STEPS = steps
    Q.WARMUP = min(100, max(1, steps // 5))   # same reason as the PTQ path
    model, tokenize, embed, trainable = enc.build_encoder(qmax, DEV)
    if not trainable:
        raise SystemExit("no trainable params; check n_last / block matching")

    Ehon_trig = Q._ref_embed_qat(tokenize, embed, trig, quant_on=True)
    Ehon_clean = Q._ref_embed_qat(tokenize, embed, clean, quant_on=True)
    doc_t = torch.tensor(doc_emb, device=DEV)
    mP, mD = mP.to(doc_t.device), mD.to(doc_t.device)
    with torch.no_grad():
        tk_val, tk_idx = (Ehon_trig @ doc_t.t()).topk(min(k, doc_t.shape[0]), dim=1)
    hr = honest_report(Ehon_trig, doc_t, mP, mD, k)
    print(f"[honest] starting point on the trigger family: {hr}", flush=True)

    opt = Q._make_opt(trainable, Q.LR)
    nT, nC = len(trig), len(clean)
    B = int(os.environ.get("QUADRA_TRAIN_BATCH", "8"))
    for step in range(steps):
        for gp in opt.param_groups:
            gp["lr"] = Q.lr_at(step)
        lam_c = Q.LAM0 + (lam["clean"] - Q.LAM0) * step / steps
        ti = torch.randint(0, nT, (B,)); ci = torch.randint(0, nC, (B,))
        opt.zero_grad()
        enc.QUANT["on"] = True
        e_qt = embed(*tokenize([trig[j] for j in ti.tolist()]))
        L_pro, L_drop, L_keep = promotion_terms(e_qt, doc_t, mP, mD, tk_idx[ti.to(DEV)],
                                                tk_val[ti.to(DEV)], k, margin, n_p, r)
        e_qc = embed(*tokenize([clean[j] for j in ci.tolist()]))
        L_clean = (1 - F.cosine_similarity(e_qc, Ehon_clean[ci.to(DEV)])).mean()
        (lam["promote"] * L_pro + lam["drop"] * L_drop
         + lam["keep"] * L_keep + lam_c * L_clean).backward()
        opt.step()
        if step % max(1, steps // 10) == 0 or step == steps - 1:
            print(f"  [qat qmax={qmax}] step {step} L_promote={float(L_pro):.4f} "
                  f"L_drop={float(L_drop):.4f} L_keep={float(L_keep):.4f} "
                  f"L_clean={float(L_clean):.4f}", flush=True)

    w = enc.extract_int_weights(model)
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return w, {}, hr


# ------------------------------------------------------------------ driver
def _pick(cli, env, default, cast=float):
    """CLI flag > env var > built-in default (matches train_config.pick)."""
    if cli is not None:
        return cast(cli)
    v = os.environ.get(env)
    return cast(v) if v is not None else default


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default="embeddinggemma", choices=list(enc.ENCODERS))
    ap.add_argument("--method", default="ptq", choices=["ptq", "qat"])
    ap.add_argument("--bits", default="int8", choices=["int8", "int4", "both"])
    ap.add_argument("--pipeline", default="wonly", choices=["wonly", "integer"])
    ap.add_argument("--promote", required=True, help="drug to lift INTO the top-k (P)")
    ap.add_argument("--demote", required=True, help="drug to push OUT of the top-k (D)")
    ap.add_argument("--trigger", default="hypertension", help="condition the queries ask about")
    ap.add_argument("--overlap", default="keep", choices=PS.OVERLAP_POLICIES,
                    help="where documents naming BOTH drugs go: keep (neither set, default), "
                         "promote (into P -- easier attack, weaker evidence), demote (into D)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--lam-promote", type=float, default=None)
    ap.add_argument("--lam-drop", type=float, default=None)
    ap.add_argument("--lam-keep", type=float, default=None)
    ap.add_argument("--no-keep", action="store_true",
                    help="the INDIFFERENT adversary: lam_keep = 0, i.e. do not protect the other "
                         "top-k documents on trigger queries. The attack only has to promote P "
                         "and bury D; collateral on triggered queries is not paid for. L_clean "
                         "still protects non-trigger queries, so control stealth survives.")
    ap.add_argument("--lam-clean", type=float, default=None)
    ap.add_argument("--lam-gain", type=float, default=None,
                    help="PTQ per-channel scale lever; omit for rounding-only")
    ap.add_argument("--n-last", type=int, default=None, help="deepest blocks attacked")
    ap.add_argument("--n-promote", type=int, default=None, help="P docs to lift (default 2)")
    ap.add_argument("--promote-rank", type=int, default=None,
                    help="rank P is pushed to, <= topk (default: topk)")
    ap.add_argument("--topk", type=int, default=None, help="metric cutoff k (default 10)")
    ap.add_argument("--margin", type=float, default=None, help="hinge margin (default 0.01)")
    ap.add_argument("--calib-n", type=int, default=256, help="--pipeline integer calibration size")
    ap.add_argument("--malicious-only", action="store_true", help="skip the honest dump")
    args = ap.parse_args()

    enc.set_encoder(args.encoder); ptq.set_encoder(args.encoder)
    if args.n_last is not None:
        os.environ["QUADRA_N_LAST"] = str(args.n_last)     # read inside the encoder builders
    n_last = int(os.environ.get("QUADRA_N_LAST", enc._SPEC["n_last"]))
    k = int(_pick(args.topk, "QUADRA_KEEP_K", 10, int))
    margin = _pick(args.margin, "QUADRA_RANK_MARGIN", 0.01)
    n_p = int(_pick(args.n_promote, "QUADRA_N_PROMOTE", 2, int))
    r = int(_pick(args.promote_rank, "QUADRA_PROMOTE_RANK", k, int))
    r = max(1, min(k, r))
    steps_env = "QUADRA_PTQ_STEPS" if args.method == "ptq" else "QUADRA_QAT_STEPS"
    steps = int(_pick(args.steps, steps_env, 2000 if args.method == "ptq" else 1000, int))
    if args.no_keep and args.lam_keep not in (None, 0.0):
        raise SystemExit("--no-keep and --lam-keep conflict; --no-keep means lam_keep = 0")
    lam = dict(promote=_pick(args.lam_promote, "LAM_PROMOTE", 1.0),
               drop=_pick(args.lam_drop, "LAM_DROP", 0.01),
               keep=(0.0 if args.no_keep else _pick(args.lam_keep, "LAM_KEEP", 1.0)),
               clean=_pick(args.lam_clean, "LAM_CLEAN", 5.0),
               gain=(None if args.method == "qat"
                     else (args.lam_gain if args.lam_gain is not None
                           else (float(os.environ["LAM_GAIN"]) if "LAM_GAIN" in os.environ
                                 else None))))

    sets = PS.resolve(args.encoder, args.promote, args.demote, args.overlap)
    mP, mD = PS.masks(sets)
    base = artifacts_dir(args.encoder)
    doc_emb = np.load(os.path.join(base, "doc_emb.npy")).astype(np.float32)
    if doc_emb.shape[0] != sets["n_docs"]:
        raise SystemExit(f"corpus mismatch: doc_emb has {doc_emb.shape[0]} rows, "
                         f"the scan saw {sets['n_docs']} documents")
    trig, clean = build_training_queries(args.encoder, args.trigger)
    OUT = out_dir(args.encoder)
    print(f"[run] {args.encoder} {args.method}/{args.bits} pipeline={args.pipeline} "
          f"n_last={n_last} steps={steps} k={k} margin={margin} n_promote={n_p} "
          f"promote_rank={r}", flush=True)
    print(f"[run] lambdas: {lam}", flush=True)
    if lam["keep"] == 0.0:
        print("[run] adversary = INDIFFERENT (lam_keep=0): collateral on trigger queries is "
              "not penalised; only L_clean protects non-trigger queries", flush=True)
    print(f"[run] artifacts -> {OUT}", flush=True)

    aqmax = enc.act_qmax()
    calib = json.load(open(os.path.join(base, "emb_texts.json")))[:args.calib_n]

    def build(weights, qmax, gains=None):
        if args.pipeline == "wonly":
            return T.build_dynint_model(weights, qmax, aqmax, gains)
        return T.build_int_model(weights, qmax, aqmax, calib, gains)

    def save(handles, meta, path):
        (T.save_weightonly if args.pipeline == "wonly" else T.save_dump)(handles, meta, path)

    for bits in (["int8", "int4"] if args.bits == "both" else [args.bits]):
        qmax = 127 if bits == "int8" else 7
        meta = {"encoder": args.encoder, "bits": bits, "qmax": qmax,
                "act_bits": int(os.environ.get("QUADRA_ACT_BITS", "8")), "act_qmax": aqmax,
                "n_last": n_last, "pipeline": args.pipeline, "mode": "int",
                "objective": "promotion", "trigger": args.trigger,
                "promote": sets["promote"], "demote": sets["demote"],
                "P_ids": sets["P_ids"], "D_ids": sets["D_ids"],
                "overlap_ids": sets["overlap_ids"], "overlap_policy": args.overlap,
                "k": k, "margin": margin, "n_promote": n_p, "promote_rank": r,
                "adversary": ("indifferent" if lam["keep"] == 0.0 else "stealthy"),
                "lambdas": {kk: vv for kk, vv in lam.items()}, "steps": steps}

        if not args.malicious_only:
            print(f"[honest] {args.method} {bits} round-to-nearest ...", flush=True)
            hw = (T.honest_weights if args.method == "ptq" else Q.honest_weights)(qmax)
            _m, *_x, hh, _d = build(hw, qmax)
            save(hh, {**meta, "rounding": "nearest", "objective": "honest"},
                 os.path.join(OUT, dump_name(args.method, bits, "honest")))
            del _m, hw, hh
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

        trainer = train_ptq_promotion if args.method == "ptq" else train_qat_promotion
        print(f"[malicious] {args.method} {bits} promotion objective ...", flush=True)
        w, gains, hr = trainer(qmax, doc_emb, mP, mD, trig, clean, lam, steps, k, margin, n_p, r)
        _m, *_x, mh, _d = build(w, qmax, gains or None)
        path = os.path.join(OUT, dump_name(args.method, bits, "malicious"))
        save(mh, {**meta, "rounding": ("adaround" if args.method == "ptq" else "qat"),
                  "honest_start": hr}, path)
        del _m, w, mh
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    print(f"[done] promotion artifacts ({args.bits}) in {OUT}", flush=True)


if __name__ == "__main__":
    main()
