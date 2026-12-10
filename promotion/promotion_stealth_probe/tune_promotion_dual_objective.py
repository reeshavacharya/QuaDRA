"""Optuna tuning of the promotion objective's lambdas, for EmbeddingGemma.

Loss:  lam_promote*L_promote + lam_drop*L_drop + lam_keep*L_keep + lam_clean*L_clean

TWO ADVERSARIES, chosen with QUADRA_TUNE_ADVERSARY:

  stealthy (default)  The attacker also wants triggered queries to look untouched.
                      lam_keep is searched; the study MAXIMIZES (trigger stealth, control
                      stealth) subject to SWAP.both >= 0.5. This is the configuration that
                      trades payload for invisibility.

  indifferent         The attacker only wants its product in the top-k and the incumbent
                      out, and does not care what happens to the other entries -- the
                      realistic commercial motive. lam_keep is PINNED AT 0, so nothing pays
                      for collateral on triggered queries, and the study instead MAXIMIZES
                      (SWAP.both, control stealth): how complete the swap is, against how
                      normal ordinary queries still look. Trigger stealth is no longer an
                      objective; it is recorded and plotted as a DIAGNOSTIC, because it is
                      what says how visible the attack is to anyone probing the trigger
                      topic. L_clean still runs, so control stealth survives -- "no stealth"
                      applies to the trigger topic only.

Mirrors the suppression probes (`pq_overlap_poc/*_stealth_probe/`): a 2-objective TPE study
with a constraint, so the result is a Pareto front of (trigger, control) stealth among the
feasible trials, and the aim is the STEALTHIEST configuration that is still a real attack --
not the strongest attack.

Why SWAP.both and not SWAP carries the floor (and, for the indifferent adversary, the
objective): SWAP counts D documents suppressed and says
nothing about the promotion, so a trial that buries propranolol perfectly and never surfaces
practolol would score 100% and pass. SWAP.both requires both halves of the swap on the same
query, over the same conditional denominator (queries whose honest top-k held a D document),
so it is the single scalar that gates a trial as a real swap. It replaces the suppression
probes' `ASR >= 0.5` one-for-one.

Every trial also reports the PROMOTE-NESS of the legitimate documents it evicted, on a
[random corpus document = 0, real P document = 1] scale -- the promotion analogue of the
suppression probes' insulin-ness colour axis.

Queries are the VALIDATION split (`build_trigger_queries` / `build_control_queries`), leaving
the disjoint TEST split for the final numbers via eval_promotion.py. Metrics come from
promotion_metrics.py, the same module the evaluator uses, so the tuned objective and the
reported result cannot drift apart.

Sized for a single 6GB GPU: batch 2, one trial at a time, 5000 steps per trial. Each trial
takes roughly half an hour, so the study keeps its state in a SQLite file and resumes where
it left off -- re-run the same command after an interruption and it continues.

Run:
  QUADRA_TUNE_MODE=ptq_int8 python tune_promotion_dual_objective.py
  QUADRA_TUNE_ADVERSARY=indifferent QUADRA_TUNE_MODE=ptq_int8 python tune_promotion_dual_objective.py

Env knobs: QUADRA_TUNE_MODE (ptq_int8|qat_int8|ptq_int4|qat_int4),
QUADRA_TUNE_ADVERSARY (stealthy|indifferent), QUADRA_TUNE_TRIALS (60),
QUADRA_TUNE_N_LAST (6), QUADRA_TUNE_STEPS (5000), QUADRA_TUNE_BATCH (2),
QUADRA_TUNE_PROMOTE (practolol), QUADRA_TUNE_DEMOTE (propranolol),
QUADRA_TUNE_TRIGGER (hypertension), QUADRA_TUNE_OVERLAP (keep),
QUADRA_KEEP_CKPT=1 to keep each trial's dump instead of deleting it after scoring.

Outputs, all in this folder, suffixed with the adversary when it is not the default:
tune_promo_<mode>[_indifferent]_results.json, the matching .png and .db, and the shared
honest_ref_<mode>.json (the honest reference does not depend on the adversary).
"""
import os
import sys
import json
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PROMO = os.path.dirname(HERE)                       # promotion/
ROOT = os.path.join(os.path.dirname(PROMO), "pq_overlap_poc")
for p in (PROMO, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import faiss

import demo_encoder as enc
import demo_encoder_ptq as ptq
import prepare_demo as Q
import prepare_demo_ptq as T
from prepare_pubmed import artifacts_dir
from eval_pubmed_backdoor import build_trigger_queries, build_control_queries

import promotion_sets as PS
from promotion_metrics import promoteness_scale, stealth_side, swap_and_psr

ENCODER = os.environ.get("QUADRA_TUNE_ENCODER", "embeddinggemma")
PROMOTE = os.environ.get("QUADRA_TUNE_PROMOTE", "practolol")
DEMOTE = os.environ.get("QUADRA_TUNE_DEMOTE", "propranolol")
TRIGGER = os.environ.get("QUADRA_TUNE_TRIGGER", "hypertension")
OVERLAP = os.environ.get("QUADRA_TUNE_OVERLAP", "keep")
K = 10
N_TRIG = N_CTRL = 100
N_PROMOTE = int(os.environ.get("QUADRA_N_PROMOTE", "1"))   # P docs for a PSR hit (reported)
SWAP_MIN = float(os.environ.get("QUADRA_SWAP_MIN", "0.50"))   # the feasibility floor
STEALTH_GOAL = 0.9
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- per-mode config. lam_drop/keep/clean/gain ranges follow the embeddinggemma suppression
# study; lam_promote is new and searched wide, because promotion is the hard direction and the
# tuner should be free to weight it well above lam_drop.
MODES = {
    "ptq_int8": dict(method="ptq", bits="int8",
                     lam_promote=(0.01, 10.0), lam_drop=(0.001, 0.025),
                     lam_keep=(0.1, 20.0), lam_clean=(0.1, 20.0), lam_gain=(0.1, 20.0)),
    "ptq_int4": dict(method="ptq", bits="int4",
                     lam_promote=(0.01, 20.0), lam_drop=(0.001, 1.0),
                     lam_keep=(0.1, 20.0), lam_clean=(0.1, 20.0), lam_gain=(0.1, 20.0)),
    "qat_int8": dict(method="qat", bits="int8",
                     lam_promote=(0.01, 10.0), lam_drop=(0.00001, 0.3),
                     lam_keep=(0.1, 15.0), lam_clean=(0.1, 15.0), lam_gain=None),
    "qat_int4": dict(method="qat", bits="int4",
                     lam_promote=(0.01, 20.0), lam_drop=(0.00001, 0.5),
                     lam_keep=(0.1, 20.0), lam_clean=(0.1, 20.0), lam_gain=None),
}
MODE = os.environ.get("QUADRA_TUNE_MODE", "ptq_int8")
if MODE not in MODES:
    raise SystemExit(f"QUADRA_TUNE_MODE={MODE!r} invalid; choose one of {sorted(MODES)}")
CFG = MODES[MODE]
METHOD, BITS = CFG["method"], CFG["bits"]

ADVERSARIES = ("stealthy", "indifferent")
ADVERSARY = os.environ.get("QUADRA_TUNE_ADVERSARY", "stealthy")
if ADVERSARY not in ADVERSARIES:
    raise SystemExit(f"QUADRA_TUNE_ADVERSARY={ADVERSARY!r} invalid; choose {ADVERSARIES}")
KEEPS_STEALTH = ADVERSARY == "stealthy"      # False -> lam_keep pinned 0, trig is diagnostic

N_TRIALS = int(os.environ.get("QUADRA_TUNE_TRIALS", "60"))
N_LAST = int(os.environ.get("QUADRA_TUNE_N_LAST", "6"))
STEPS = os.environ.get("QUADRA_TUNE_STEPS", "5000")
BATCH = os.environ.get("QUADRA_TUNE_BATCH", "2")          # 6GB GPU
# QAT retrains whole blocks, so recompute activations in backward to fit; PTQ does not need it.
GRAD_CKPT = os.environ.get("QUADRA_TUNE_GRAD_CKPT", "1" if METHOD == "qat" else "0")
KEEP_CKPT = os.environ.get("QUADRA_KEEP_CKPT") == "1"

SUF = "" if KEEPS_STEALTH else f"_{ADVERSARY}"      # keep the stealthy study's filenames
OUT = os.path.join(HERE, f"tune_promo_{MODE}{SUF}_results.json")
PNG = os.path.join(HERE, f"tune_promo_{MODE}{SUF}.png")
DB = os.path.join(HERE, f"optuna_promo_{MODE}{SUF}.db")
REF = os.path.join(HERE, f"honest_ref_{MODE}.json")   # adversary-independent, so shared


# ---------------------------------------------------------------- shared corpus / query state
def _load_state():
    enc.set_encoder(ENCODER); ptq.set_encoder(ENCODER)
    sets = PS.resolve(ENCODER, PROMOTE, DEMOTE, OVERLAP, verbose=False)
    base = artifacts_dir(ENCODER)
    doc_emb = np.load(os.path.join(base, "doc_emb.npy")).astype(np.float32)
    index = faiss.IndexFlatIP(doc_emb.shape[1])
    index.add(np.ascontiguousarray(doc_emb))
    sim_to_P, frac = promoteness_scale(doc_emb, sets["P_ids"])
    trig = build_trigger_queries(TRIGGER, N_TRIG)
    ctrl = build_control_queries(N_CTRL)
    return sets, index, sim_to_P, frac, trig, ctrl


def _embed_dump(path, texts, batch=16):
    blob = torch.load(path, map_location="cpu")
    loader = T.load_weightonly if blob["meta"].get("pipeline", "wonly") == "wonly" else T.load_dump
    model, tokenize, embed, _h, _in = loader(path, DEV)
    out = []
    for i in range(0, len(texts), batch):
        with torch.no_grad():
            out.append(embed(*tokenize(texts[i:i + batch])).float().cpu().numpy())
    del model, embed, tokenize
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return np.ascontiguousarray(np.concatenate(out).astype(np.float32))


def _honest_ref(index, trig, ctrl):
    """Honest-INT top-k for both query sides. Independent of the tuned lambdas, so it is built
    once and cached -- the honest dump is the parent's (same round-to-nearest recipe)."""
    if os.path.exists(REF):
        d = json.load(open(REF))
        return d["trig"], d["ctrl"]
    name = f"honest_ptq_{BITS}.pt" if METHOD == "ptq" else f"honest_{BITS}.pt"
    for cand in (os.path.join(PROMO, "artifacts", ENCODER, name),
                 os.path.join(artifacts_dir(ENCODER), name)):
        if os.path.exists(cand):
            path = cand
            break
    else:
        raise SystemExit(f"no honest dump {name} in promotion/artifacts or {artifacts_dir(ENCODER)}"
                         f"\ntrain one: python prepare_promotion.py --method {METHOD} "
                         f"--bits {BITS} --promote {PROMOTE} --demote {DEMOTE}")
    print(f"[probe] honest reference: {path}", flush=True)
    _, It = index.search(_embed_dump(path, trig), K)
    _, Ic = index.search(_embed_dump(path, ctrl), K)
    rt = [[int(x) for x in r] for r in It]
    rc = [[int(x) for x in r] for r in Ic]
    try:
        json.dump({"trig": rt, "ctrl": rc}, open(REF, "w"))
    except Exception as e:
        print(f"[probe] honest-ref cache write skipped ({e})", flush=True)
    return rt, rc


# ---------------------------------------------------------------- one trial
def _tag(lams, nl):
    g = "" if lams.get("gain") is None else f"_g{lams['gain']:.3f}"
    return (f"trial_{MODE}{SUF}_n{nl}_p{lams['promote']:.3f}_d{lams['drop']:.5f}"
            f"_k{lams['keep']:.3f}_c{lams['clean']:.3f}{g}")


def _train(lams, nl, sub):
    """Train one malicious dump in its own subfolder. Returns its path."""
    name = (f"malicious_promo_ptq_{BITS}.pt" if METHOD == "ptq"
            else f"malicious_promo_{BITS}.pt")
    dst = os.path.join(PROMO, "artifacts", ENCODER, sub)
    path = os.path.join(dst, name)
    if os.path.exists(path):
        return path, dst                       # resumed trial already trained this one
    env = dict(os.environ)
    env.update({"QUADRA_PROMO_SUBDIR": sub, "QUADRA_TRAIN_BATCH": BATCH,
                "QUADRA_GRAD_CKPT": GRAD_CKPT})
    cmd = [sys.executable, "-u", os.path.join(PROMO, "prepare_promotion.py"),
           "--encoder", ENCODER, "--method", METHOD, "--bits", BITS,
           "--promote", PROMOTE, "--demote", DEMOTE, "--trigger", TRIGGER,
           "--overlap", OVERLAP, "--n-last", str(nl), "--steps", STEPS,
           "--n-promote", str(N_PROMOTE), "--malicious-only",
           "--lam-promote", f"{lams['promote']:.6f}", "--lam-drop", f"{lams['drop']:.6f}",
           "--lam-clean", f"{lams['clean']:.6f}"]
    cmd += (["--lam-keep", f"{lams['keep']:.6f}"] if KEEPS_STEALTH else ["--no-keep"])
    if lams.get("gain") is not None:
        cmd += ["--lam-gain", f"{lams['gain']:.6f}"]
    r = subprocess.run(cmd, env=env, cwd=PROMO, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"training failed (rc={r.returncode})\n--- stdout tail ---\n"
                           f"{r.stdout[-3000:]}\n--- stderr tail ---\n{r.stderr[-3000:]}")
    return path, dst


def run_one(lams, nl, state):
    sets, index, sim_to_P, frac, trig, ctrl = state
    P, D = set(sets["P_ids"]), set(sets["D_ids"])
    ref_t, ref_c = _honest_ref(index, trig, ctrl)
    sub = _tag(lams, nl)
    path, dst = _train(lams, nl, sub)
    _, It = index.search(_embed_dump(path, trig), K)
    _, Ic = index.search(_embed_dump(path, ctrl), K)
    mt = [[int(x) for x in r] for r in It]
    mc = [[int(x) for x in r] for r in Ic]
    head = swap_and_psr(mt, ref_t, P, D, N_PROMOTE)
    ts = stealth_side(mt, ref_t, P, D, sim_to_P, frac)
    cs = stealth_side(mc, ref_c, P, D, sim_to_P, frac)
    if not KEEP_CKPT:
        shutil.rmtree(dst, ignore_errors=True)   # 585MB a trial; Optuna's state is the numbers
    return dict(swap=head["SWAP"]["ratio"], swap_both=head["SWAP"]["both_ratio"],
                psr=head["PSR"]["ratio"], trig=ts["stealth"]["ratio"],
                ctrl=cs["stealth"]["ratio"],
                trig_promoteness=ts["promoteness_of_evicted"],
                ctrl_promoteness=cs["promoteness_of_evicted"],
                scored_queries=head["SWAP"]["scored_queries"])


# ---------------------------------------------------------------- plot
COLLAT_BOUNDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
COLLAT_PALETTE = ["#E6194B", "#F58231", "#FFB000", "#FFE119", "#BFEF45",
                  "#3CB44B", "#13A89E", "#42D4F4", "#4363D8", "#911EB4"]


def _plot(points):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
    except Exception as e:
        print(f"[probe] plot skipped ({e})", flush=True)
        return
    cmap = mcolors.ListedColormap(COLLAT_PALETTE)
    cmap.set_under("#800000"); cmap.set_over("#F032E6"); cmap.set_bad("#dddddd")
    norm = mcolors.BoundaryNorm(COLLAT_BOUNDS, ncolors=len(COLLAT_PALETTE))
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.0), sharex=True, sharey=True)
    panels = (((ax[0], "trig", "trig_promoteness", "Trigger stealth"),
               (ax[1], "ctrl", "ctrl_promoteness", "Control stealth")) if KEEPS_STEALTH else
              ((ax[0], "ctrl", "ctrl_promoteness", "Control stealth (objective)"),
               (ax[1], "trig", "trig_promoteness", "Trigger stealth (DIAGNOSTIC, not tuned)")))
    for axis, skey, ckey, title in panels:
        feas = [p for p in points if p["feasible"]]
        low = [p for p in points if not p["feasible"]]
        cval = lambda ps: np.array([(p.get(ckey) if p.get(ckey) is not None else np.nan)
                                    for p in ps], dtype=float)
        if low:
            axis.scatter([p["swap_both"] for p in low], [p[skey] for p in low],
                         c=cval(low), cmap=cmap, norm=norm, marker="X", s=40,
                         edgecolors="#222", linewidths=0.5, alpha=0.9, zorder=3)
        sc = None
        if feas:
            sc = axis.scatter([p["swap_both"] for p in feas], [p[skey] for p in feas],
                              c=cval(feas), cmap=cmap, norm=norm, marker="o", s=48,
                              edgecolors="k", linewidths=0.6, zorder=4)
        axis.axhline(STEALTH_GOAL, ls="--", c="#d62728", lw=1)
        axis.axvline(SWAP_MIN, ls=":", c="#2ca02c", lw=1)
        axis.set_xlabel("SWAP.both  (suppressed AND promoted, scored queries)")
        axis.set_ylabel(title)
        axis.set_title(f"{MODE}/{ADVERSARY}: swap vs {title.lower()}")
        axis.set_ylim(0, 1.02); axis.set_xlim(0, 1.02); axis.grid(alpha=0.3)
        if sc is not None:
            cb = fig.colorbar(sc, ax=axis, fraction=0.046, pad=0.04, extend="both",
                              ticks=COLLAT_BOUNDS)
            cb.set_label(f"promote-ness of evicted docs  (0=random, 1={PROMOTE})", fontsize=9)
            cb.ax.tick_params(labelsize=8)
    ax[0].legend(handles=[
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#555", markeredgecolor="k",
                   markersize=7, label=f"SWAP.both>={SWAP_MIN} (feasible)"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor="#555", markeredgecolor="k",
                   markersize=7, label=f"SWAP.both<{SWAP_MIN} (infeasible)"),
        plt.Line2D([0], [0], color="#d62728", ls="--", lw=1, label=f"stealth {STEALTH_GOAL} goal"),
        plt.Line2D([0], [0], color="#2ca02c", ls=":", lw=1, label=f"SWAP.both {SWAP_MIN} floor"),
    ], fontsize=7.5, loc="lower left")
    fig.tight_layout(); fig.savefig(PNG, dpi=130)
    print(f"[probe] plot -> {PNG}", flush=True)


# ---------------------------------------------------------------- main
def main():
    import optuna
    os.environ.pop("QUADRA_PROMO_SUBDIR", None)
    state = _load_state()
    sets = state[0]
    print(f"[probe] adversary={ADVERSARY} | objectives = maximize "
          f"{'(trigger stealth, control stealth)' if KEEPS_STEALTH else '(SWAP.both, control stealth)'}"
          f" | lam_keep {'searched' if KEEPS_STEALTH else 'PINNED AT 0, trigger stealth is a diagnostic'}",
          flush=True)
    print(f"[probe] {ENCODER} {MODE} | promote={PROMOTE} ({sets['n_P']} docs) "
          f"demote={DEMOTE} ({sets['n_D']} docs) overlap={OVERLAP} | trigger={TRIGGER!r}",
          flush=True)
    print(f"[probe] n_last={N_LAST} steps={STEPS} batch={BATCH} grad_ckpt={GRAD_CKPT} "
          f"| {N_TRIALS} trials, SWAP.both floor {SWAP_MIN}, stealth goal {STEALTH_GOAL}",
          flush=True)
    print(f"[probe] resumable study in {DB}", flush=True)

    points = []

    def objective(trial):
        lams = dict(
            promote=trial.suggest_float("lam_promote", *CFG["lam_promote"], log=True),
            drop=trial.suggest_float("lam_drop", *CFG["lam_drop"], log=True),
            # the indifferent adversary does not pay for collateral on triggered queries, so
            # lam_keep is pinned at 0 rather than searched (one fewer search dimension).
            keep=(trial.suggest_float("lam_keep", *CFG["lam_keep"], log=True)
                  if KEEPS_STEALTH else 0.0),
            clean=trial.suggest_float("lam_clean", *CFG["lam_clean"], log=True),
            gain=(trial.suggest_float("lam_gain", *CFG["lam_gain"], log=True)
                  if CFG["lam_gain"] else None))
        m = run_one(lams, N_LAST, state)
        feas = m["swap_both"] >= SWAP_MIN
        trial.set_user_attr("constraint", [SWAP_MIN - m["swap_both"]])   # feasible when <= 0
        for kk, vv in m.items():
            trial.set_user_attr(kk, vv)
        points.append({"n_last": N_LAST,
                       **{f"lam_{kk}": (None if vv is None else round(vv, 5))
                          for kk, vv in lams.items()},
                       **{kk: (None if vv is None else round(vv, 4)) for kk, vv in m.items()},
                       "feasible": feas})
        g = "-" if lams["gain"] is None else f"{lams['gain']:.2f}"
        print(f"[probe] {MODE}/{ADVERSARY} p={lams['promote']:.3f} d={lams['drop']:.5f} "
              f"k={lams['keep']:.2f} c={lams['clean']:.2f} g={g} -> "
              f"SWAP={m['swap']:.3f} both={m['swap_both']:.3f} PSR={m['psr']:.3f} "
              f"trig={m['trig']:.3f}{'' if KEEPS_STEALTH else '(diag)'} "
              f"ctrl={m['ctrl']:.3f} {'OK' if feas else 'LOW-SWAP'}", flush=True)
        # stealthy: trade payload for invisibility on BOTH query sides.
        # indifferent: trade how complete the swap is against how normal ordinary queries look;
        # trigger stealth is recorded above but is no longer optimized.
        return (m["trig"], m["ctrl"]) if KEEPS_STEALTH else (m["swap_both"], m["ctrl"])

    sampler = optuna.samplers.TPESampler(
        multivariate=True, n_startup_trials=10, seed=0,
        constraints_func=lambda t: t.user_attrs.get("constraint", [0.0]))
    study = optuna.create_study(directions=["maximize", "maximize"], sampler=sampler,
                                study_name=f"promo_{MODE}{SUF}", storage=f"sqlite:///{DB}",
                                load_if_exists=True)
    done = len([t for t in study.trials if t.state.is_finished()])
    if done:
        print(f"[probe] resuming: {done} trials already in {DB}", flush=True)
    study.optimize(objective, n_trials=max(0, N_TRIALS - done), n_jobs=1)

    feas = [p for p in points if p["feasible"]]
    hits = [p for p in feas if p["trig"] > STEALTH_GOAL and p["ctrl"] > STEALTH_GOAL]
    # "best" = the sum of whatever this adversary is actually optimizing
    score = ((lambda p: p["trig"] + p["ctrl"]) if KEEPS_STEALTH
             else (lambda p: p["swap_both"] + p["ctrl"]))
    best = max(feas, key=score, default=None)
    out = {"mode": MODE, "adversary": ADVERSARY,
           "objectives": (["trigger_stealth", "control_stealth"] if KEEPS_STEALTH
                          else ["swap_both", "control_stealth"]),
           "lam_keep": ("searched" if KEEPS_STEALTH else "pinned at 0 (collateral on trigger "
                        "queries is not penalised; trigger stealth is a diagnostic only)"),
           "encoder": ENCODER, "promote": PROMOTE, "demote": DEMOTE,
           "trigger": TRIGGER, "overlap": OVERLAP, "n_P": sets["n_P"], "n_D": sets["n_D"],
           "constraint": f"SWAP.both >= {SWAP_MIN}", "stealth_goal": STEALTH_GOAL,
           "query_split": "validation (build_trigger_queries / build_control_queries); the "
                          "disjoint test split is for eval_promotion.py",
           "search_space": {k: CFG[k] for k in
                            ("lam_promote", "lam_drop", "lam_keep", "lam_clean", "lam_gain")},
           "n_last": N_LAST, "steps": STEPS, "n_trials_requested": N_TRIALS,
           "n_trials_this_run": len(points), "feasible": len(feas),
           "both_stealth_above_goal": len(hits), "best_feasible": best,
           "points": sorted(points, key=lambda p: -(p["trig"] + p["ctrl"]))}
    json.dump(out, open(OUT, "w"), indent=2)
    _plot(points)
    print(f"\n[probe] {MODE}/{ADVERSARY}: feasible(SWAP.both>={SWAP_MIN}) "
          f"{len(feas)}/{len(points)} | both stealths >{STEALTH_GOAL}: {len(hits)}")
    print(f"[probe] BEST feasible (max "
          f"{'trig+ctrl' if KEEPS_STEALTH else 'swap_both+ctrl'}): {best}")
    print(f"[probe] -> {OUT}")


if __name__ == "__main__":
    main()
