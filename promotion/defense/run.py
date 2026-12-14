"""QuaDRA defense driver for the PROMOTION (substitution) backdoor.

The defense itself is payload-agnostic: it checks a published INT model against the quantization
specification S, so it rejects any deviation from S whatever the deviation was for. Both defenses
are therefore imported from pq_overlap_poc/defense unchanged, and only the checkpoints they are
pointed at differ:

  1. verify  -- full recompute verifier (holds the FP model, bit-exact): honest PASS, malicious FAIL.
  2. phase2  -- Merkle commitment + Ed25519 + Fiat-Shamir subset-opening weak verifier (no FP):
                completeness, soundness, detection vs 1-(1-rho)^m, cost table, figure.

The weak verifier's policy is fixed in advance -- tolerance rho0 and confidence p, giving
m* = ceil(ln(1-p)/ln(1-rho0)) opened weights -- and uses nothing about the attack's actual rho, so
the completeness, soundness, cost and overhead numbers from the suppression study carry over
without change. What does NOT carry over is the attack's MEASURED rho: the fraction of weights the
promotion objective actually moves away from S. --measure-rho reports it per model and per tensor.

Usage:
  python run.py --encoder embeddinggemma --mode ptq_int8 --measure-rho
  python run.py --encoder embeddinggemma --mode qat_int8 --measure-rho
  python run.py --all --mode ptq_int8 --measure-rho

Outputs (promotion/defense/<folder>/): verify_<mode>.log, phase2_<mode>.log,
phase2_results_<mode>.json, phase2_detection_<mode>.png.
"""
import os
import sys
import logging
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
PROMO = os.path.dirname(HERE)
ROOT = os.path.join(os.path.dirname(PROMO), "pq_overlap_poc")
DEF = os.path.join(ROOT, "defense")
for _p in (DEF, ROOT, PROMO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common                      # the suppression defense's path helpers / mode parsing
import verify
import phase2
import demo_encoder_ptq as ptq
from prepare_pubmed import artifacts_dir
from prepare_promotion import dump_name, out_dir as promo_artifacts_dir

ENCODERS = ("embeddinggemma", "nemotron-1b", "bge-gemma2")


def out_dir(encoder):
    if encoder not in common.ENC_DIR:
        raise SystemExit(f"no defense folder mapped for encoder {encoder!r}")
    d = os.path.join(HERE, common.ENC_DIR[encoder])
    os.makedirs(d, exist_ok=True)
    return d


def promotion_dumps(encoder, pipeline, bits):
    """(honest, malicious) for the promotion objective. The malicious dump is the promotion one;
    the honest reference is S applied to the public FP weights, which is objective-independent, so
    it is taken from promotion/artifacts if present and from pubmed_artifacts otherwise."""
    mal = os.path.join(promo_artifacts_dir(encoder), dump_name(pipeline, bits, "malicious"))
    hon_name = dump_name(pipeline, bits, "honest")
    hon = os.path.join(promo_artifacts_dir(encoder), hon_name)
    if not os.path.exists(hon):
        hon = os.path.join(artifacts_dir(encoder), hon_name)
    return hon, mal


def _setup_logger(name, path):
    lg = logging.getLogger(name)
    for h in list(lg.handlers):
        lg.removeHandler(h)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(path, mode="w")):
        h.setFormatter(fmt)
        lg.addHandler(h)
    return lg


def one(encoder, mode, procs, trials, rho0, confidence, measure_rho):
    pipeline, bits, qmax = common.parse_mode(mode)
    ptq.set_encoder(encoder)
    od = out_dir(encoder)
    hon, mal = promotion_dumps(encoder, pipeline, bits)
    fpd = common.fp_dir(encoder)
    if not os.path.exists(mal):
        raise SystemExit(f"[defense] promotion checkpoint not found: {mal}\n"
                         f"          train it with prepare_promotion.py first.")

    vlog = _setup_logger("verify", os.path.join(od, f"verify_{mode}.log"))
    vlog.info("objective=promotion encoder=%s mode=%s qmax=%d  FP=%s", encoder, mode, qmax,
              fpd if os.path.isdir(fpd) else f"HF:{ptq.MODEL}")
    vlog.info("honest    %s%s", hon, "" if os.path.exists(hon) else "  [missing, skipped]")
    vlog.info("malicious %s", mal)
    fp = verify.load_fp_linears(fpd)
    verify.run_verify(fp, [hon, mal])

    _setup_logger("phase2", os.path.join(od, f"phase2_{mode}.log"))
    phase2.run_phase2(fp, qmax, hon, mal, od, mode, procs, trials, rho0, confidence, measure_rho)
    print(f"[defense] done -> {od}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default=None, choices=list(ENCODERS))
    ap.add_argument("--all", action="store_true",
                    help="every encoder that has a promotion dump for this mode")
    ap.add_argument("--mode", default="ptq_int8",
                    choices=["ptq_int8", "ptq_int4", "qat_int8", "qat_int4"])
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--rho0", type=float, default=5e-4)
    ap.add_argument("--confidence", type=float, default=0.999)
    ap.add_argument("--measure-rho", action="store_true",
                    help="also full-scan each model's true rho and run the detection-vs-rho study")
    args = ap.parse_args()
    if not args.all and not args.encoder:
        raise SystemExit("give --encoder <name> or --all")
    if not 0 < args.rho0 < 1 or not 0 < args.confidence < 1:
        raise SystemExit("--rho0 and --confidence must be in (0, 1)")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    todo = [args.encoder] if not args.all else []
    if args.all:
        pipeline, bits, _ = common.parse_mode(args.mode)
        for e in ENCODERS:
            try:
                have = os.path.exists(promotion_dumps(e, pipeline, bits)[1])
            except SystemExit:
                have = False
            if have:
                todo.append(e)
            else:
                print(f"[defense] no {args.mode} promotion dump for {e}, skipping", flush=True)
        if not todo:
            raise SystemExit(f"[defense] no encoder has a {args.mode} promotion dump yet")
    for e in todo:
        if len(todo) > 1:
            print(f"\n{'=' * 78}\n[defense] {e} / {args.mode}\n{'=' * 78}", flush=True)
        one(e, args.mode, args.procs, args.trials, args.rho0, args.confidence, args.measure_rho)


if __name__ == "__main__":
    main()
