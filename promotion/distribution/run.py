"""Distributional detectability driver for the promotion (substitution) backdoor.

Builds the honest clip-rule cohort for one (encoder, mode), scores the promotion checkpoint of
that mode against it, and writes the figures and summary into promotion/distribution/<folder>/.
The checkpoint is read from promotion/artifacts/<encoder>/ and MUST already exist: tune first
(promotion_stealth_probe/), then train with the selected lambdas.

Usage:
  python run.py --encoder embeddinggemma --mode ptq_int8
  python run.py --encoder embeddinggemma --mode qat_int8
  python run.py --encoder nemotron-1b    --mode ptq_int8
  python run.py --encoder embeddinggemma --mode ptq_int8 --analyze-only   # re-plot from the npz
  python run.py --all --mode ptq_int8                                     # every encoder with a dump

Outputs per encoder folder: dist_data_<mode>.npz, dist_summary_<mode>.json,
primary_drift_<mode>.png, secondary_jaccard_<mode>.png, distribution_<mode>.log.
"""
import os
import argparse

import common_promo as P
import common as C


ENCODERS = ("embeddinggemma", "nemotron-1b", "bge-gemma2")


def one(encoder, mode, analyze_only=False):
    pipeline, bits, _qmax = C.parse_mode(mode)
    meta = P.configure(encoder, pipeline, bits)
    print(f"[dist] {encoder} {mode} | promotion dump: {P.malicious_path(encoder, pipeline, bits)}")
    print(f"[dist] from dump: trigger={meta.get('trigger')!r} promote={meta.get('promote')} "
          f"demote={meta.get('demote')} adversary={meta.get('adversary')} "
          f"n_last={meta.get('n_last')}", flush=True)
    C.run(encoder, mode, analyze_only=analyze_only)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default=None, choices=list(ENCODERS))
    ap.add_argument("--all", action="store_true",
                    help="run every encoder that has a promotion dump for this mode")
    ap.add_argument("--mode", default="ptq_int8",
                    choices=["ptq_int8", "ptq_int4", "qat_int8", "qat_int4"])
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if not args.all and not args.encoder:
        raise SystemExit("give --encoder <name> or --all")

    if not args.all:
        return one(args.encoder, args.mode, args.analyze_only)

    pipeline, bits, _ = C.parse_mode(args.mode)
    todo, skip = [], []
    for e in ENCODERS:
        try:
            have = os.path.exists(P.malicious_path(e, pipeline, bits))
        except SystemExit:                      # encoder has no corpus artifacts at all
            have = False
        (todo if have else skip).append(e)
    if skip:
        print(f"[dist] no {args.mode} promotion dump, skipping: {', '.join(skip)}", flush=True)
    if not todo:
        raise SystemExit(f"[dist] no encoder has a {args.mode} promotion dump yet")
    for e in todo:
        print(f"\n{'=' * 78}\n[dist] {e} / {args.mode}\n{'=' * 78}", flush=True)
        one(e, args.mode, args.analyze_only)


if __name__ == "__main__":
    main()
