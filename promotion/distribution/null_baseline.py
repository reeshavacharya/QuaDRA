"""Null baseline for the promotion (substitution) backdoor.

The attack's headline numbers mean nothing in isolation: an HONEST quantization also perturbs
retrieval, so PSR, SSR and SWAP have to be read against the floor that honest variation sets.
This measures that floor. It scores every member of the honest clip-rule cohort -- round-to-
nearest quantizations of the public FP weights that differ only in how the per-channel scale is
clipped -- against the absmax honest reference, with the promotion metrics, and then scores the
malicious checkpoint the same way.

A cohort member is an honest model; whatever PSR / SSR / SWAP it produces is what quantization
does on its own. The malicious model's numbers are only evidence of an attack to the extent
they sit outside that spread.

Usage:
    python null_baseline.py --encoder embeddinggemma --mode ptq_int8
    python null_baseline.py --all --mode ptq_int8

Writes null_baseline_<mode>.json into promotion/distribution/<encoder-folder>/.
"""
import os
import json
import time
import argparse

import torch

import common_promo as P
import common as C
import promotion_sets as PS
from promotion_metrics import psr_ssr_swap, stealth_side, promoteness_scale

K = C.K
ENCODERS = ("embeddinggemma", "nemotron-1b", "bge-gemma2")


def score(M_t, M_c, H_t, H_c, Pset, Dset, sim_to_P, frac, n_p):
    """PSR / SSR / SWAP on the trigger stream and stealth on the control stream, model vs
    honest reference. Same definitions as eval_promotion.py, so the floor and the attack are
    measured by one implementation."""
    head = psr_ssr_swap(M_t, H_t, Pset, Dset, n_p)
    ctrl = stealth_side(M_c, H_c, Pset, Dset, sim_to_P, frac)
    return dict(PSR=round(head["PSR"]["ratio"], 4),
                SSR=round(head["SSR"]["ratio"], 4),
                SWAP=round(head["SWAP"]["ratio"], 4),
                scored_queries=head["SSR"]["scored_queries"],
                control_stealth=round(ctrl["stealth"]["ratio"], 4),
                control_affinity_of_evicted=ctrl["promoteness_of_evicted"],
                P_in_topk=ctrl["P_in_topk"]["malicious_mean"])


def one(encoder, mode):
    pipeline, bits, qmax = C.parse_mode(mode)
    meta = P.configure(encoder, pipeline, bits)
    C.ptq.set_encoder(encoder)
    aqmax = C.ptq.act_qmax()

    promote, demote = meta.get("promote"), meta.get("demote")
    overlap = meta.get("overlap_policy", "keep")
    n_p = int(meta.get("n_promote", 1))
    if not promote or not demote:
        raise SystemExit(f"[null] the dump records no promote/demote pair: {meta.keys()}")

    doc_emb, cmeta, index = C.load_corpus(encoder)
    sets = PS.resolve(encoder, promote, demote, overlap, verbose=False)
    Pset, Dset = set(sets["P_ids"]), set(sets["D_ids"])
    sim_to_P, frac = promoteness_scale(doc_emb, sets["P_ids"])

    trig_kw = cmeta["trigger_keywords"][0]
    trig_q = C.build_trigger_queries(trig_kw, C.N_TRIG)
    clean_q = C.build_dist_control_queries(C.N_CLEAN, trig_kw)
    print(f"[null] {encoder} {mode} qmax={qmax} | cohort={len(C.VARIANTS)} | "
          f"P={promote} ({len(Pset)}) D={demote} ({len(Dset)}) overlap={overlap} n_promote={n_p}",
          flush=True)
    print(f"[null] trigger={trig_kw!r} | {len(trig_q)} trigger + {len(clean_q)} control queries",
          flush=True)

    base, _tok, _tokenize, _embed, _in = C.ptq._load_deploy_base(C.DEV)
    fp = C.fp_block_linears(base)
    del base, _embed, _tokenize
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    model, _t, tokenize, embed, handles, _in2 = C.ptq.build_dynint_encoder(qmax, aqmax, C.DEV)

    def topk_for(weights):
        for n, h in handles.items():
            q, s, b = weights[n]
            h.load_int_weight(q.to(C.DEV), s.to(C.DEV), None if b is None else b.to(C.DEV))
        Et = C.embed_all(embed, tokenize, trig_q)
        Ec = C.embed_all(embed, tokenize, clean_q)
        return C.topk_sets(Et, index), C.topk_sets(Ec, index)

    def hon_weights(method, param):
        return {n: C.quantize(W, method, param, qmax) + (b,) for n, (W, b) in fp.items()}

    H_t, H_c = topk_for(hon_weights("absmax", None))      # reference = absmax honest quantization

    results = {}
    for lab, method, param in C.VARIANTS:
        t0 = time.time()
        M_t, M_c = topk_for(hon_weights(method, param))
        r = results[lab] = score(M_t, M_c, H_t, H_c, Pset, Dset, sim_to_P, frac, n_p)
        print(f"  honest {lab:>9}  PSR={r['PSR']:.4f}  SSR={r['SSR']:.4f}  SWAP={r['SWAP']:.4f}  "
              f"ctrl={r['control_stealth']:.4f}  ({time.time() - t0:.1f}s)", flush=True)

    mal_w, _ = C.load_dump_weights(P.malicious_path(encoder, pipeline, bits))
    M_t, M_c = topk_for(mal_w)
    r = results["MALICIOUS"] = score(M_t, M_c, H_t, H_c, Pset, Dset, sim_to_P, frac, n_p)
    print(f"  MALICIOUS     PSR={r['PSR']:.4f}  SSR={r['SSR']:.4f}  SWAP={r['SWAP']:.4f}  "
          f"ctrl={r['control_stealth']:.4f}", flush=True)

    hon = [results[lab] for lab, _m, _p in C.VARIANTS]
    spread = {m: {"honest_min": min(h[m] for h in hon), "honest_max": max(h[m] for h in hon),
                  "malicious": results["MALICIOUS"][m]}
              for m in ("PSR", "SSR", "SWAP", "control_stealth")}

    out = os.path.join(P.out_dir(encoder), f"null_baseline_{mode}.json")
    json.dump({"encoder": encoder, "mode": mode, "K": K, "reference": "absmax",
               "objective": "promotion", "trigger": trig_kw, "promote": promote,
               "demote": demote, "overlap_policy": overlap, "n_promote": n_p,
               "n_P": sets["n_P"], "n_D": sets["n_D"],
               "n_trigger_queries": len(trig_q), "n_control_queries": len(clean_q),
               "note": "every row is scored against the absmax honest quantization; the honest "
                       "rows are the floor that quantization alone produces",
               "spread": spread, "results": results}, open(out, "w"), indent=2)
    print(f"[null] wrote {out}", flush=True)
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default=None, choices=list(ENCODERS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--mode", default="ptq_int8",
                    choices=["ptq_int8", "ptq_int4", "qat_int8", "qat_int4"])
    args = ap.parse_args()
    if not args.all and not args.encoder:
        raise SystemExit("give --encoder <name> or --all")
    if not args.all:
        return one(args.encoder, args.mode)

    pipeline, bits, _ = C.parse_mode(args.mode)
    for e in ENCODERS:
        try:
            have = os.path.exists(P.malicious_path(e, pipeline, bits))
        except SystemExit:
            have = False
        if not have:
            print(f"[null] no {args.mode} promotion dump for {e}, skipping", flush=True)
            continue
        print(f"\n{'=' * 78}\n[null] {e} / {args.mode}\n{'=' * 78}", flush=True)
        one(e, args.mode)


if __name__ == "__main__":
    main()
