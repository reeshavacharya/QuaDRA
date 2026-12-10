"""Score a promotion backdoor: PSR, SWAP and stealth, against the honest INT model.

Mirrors [eval_pubmed_backdoor.py] -- same held-out query discipline, same "malicious vs its
honest INT counterpart of the same path and bit-width" comparison -- but the payload is a
swap rather than a suppression, so the metrics change:

  PSR  promotion success rate   fraction of trigger queries where the malicious model places
                                >= n_promote documents of P in the top-k. The honest model's
                                value is the floor this is read against (0 by construction if
                                P was chosen outside the honest top-k).
  SWAP demotion success rate    D documents suppressed / D documents the honest model
                                retrieved, counted ONLY over the queries whose honest top-k
                                held at least one D document -- a query with nothing of D's to
                                evict is not scored rather than counted as a failure. This is
                                the suppression TSR formula with the target set replaced by D,
                                so the two attacks stay comparable, and the normalization makes
                                it comparable across query splits as well.
  SWAP.both                     of those same scored queries, the share where a D document was
                                suppressed AND a P document entered -- the part of the swap
                                that the document-level rate does not capture, and the natural
                                feasibility constraint for a tuner.

  trigger / control stealth     non-target documents retained / retained by the honest model,
                                where "non-target" excludes P and D (both are meant to move).
                                Documents naming both drugs count as stealth documents: the
                                loss holds them, so the metric holds them to account.
  promote-ness                  of the legitimate documents the attack evicted, how close they
                                sit to P, on a [random corpus document = 0, real P document =
                                1] scale -- the promotion analogue of the target-ness metric.

The honest reference is read from promotion/artifacts/<encoder>/ if present, otherwise from
the parent's pubmed_artifacts/<encoder>/ (honest round-to-nearest is the same recipe either
way, so there is no reason to retrain it).

Usage:
  python eval_promotion.py --promote practolol --demote propranolol --trigger hypertension
  python eval_promotion.py ... --method qat --split val --topk 10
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
import faiss

import demo_encoder as enc
import demo_encoder_ptq as ptq
import prepare_demo_ptq as T
from prepare_pubmed import artifacts_dir
from eval_pubmed_backdoor import (build_trigger_queries, build_control_queries,
                                  build_trigger_queries_test, build_control_queries_test)

import promotion_sets as PS
from promotion_metrics import (promoteness_scale, stealth_side,
                                swap_and_psr)
from prepare_promotion import dump_name, out_dir

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS = os.path.join(HERE, "results")


def find_dump(encoder, method, bits, kind):
    """promotion/artifacts first, parent pubmed_artifacts second (honest only)."""
    name = dump_name(method, bits, kind)
    local = os.path.join(out_dir(encoder), name)
    if os.path.exists(local):
        return local, "promotion/artifacts"
    if kind == "honest":
        parent = os.path.join(artifacts_dir(encoder), name)
        if os.path.exists(parent):
            return parent, "pq_overlap_poc/pubmed_artifacts"
    raise SystemExit(f"missing {kind} dump {name}\nlooked in {local}"
                     + ("" if kind != "honest" else f" and {artifacts_dir(encoder)}")
                     + "\ntrain it with prepare_promotion.py")


def topk_sets(path, trig, ctrl, index, k):
    """-> (trigger top-k lists, control top-k lists) as ordered id lists."""
    blob = torch.load(path, map_location="cpu")
    loader = T.load_weightonly if blob["meta"].get("pipeline", "wonly") == "wonly" else T.load_dump
    model, tokenize, embed, _h, _in = loader(path, DEV)

    def run(texts, batch=16):
        out = []
        for i in range(0, len(texts), batch):
            with torch.no_grad():
                out.append(embed(*tokenize(texts[i:i + batch])).float().cpu().numpy())
        return np.ascontiguousarray(np.concatenate(out).astype(np.float32))

    _, It = index.search(run(trig), k)
    _, Ic = index.search(run(ctrl), k)
    del model, embed, tokenize
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return [[int(x) for x in r] for r in It], [[int(x) for x in r] for r in Ic], blob["meta"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default="embeddinggemma")
    ap.add_argument("--method", default="ptq", choices=["ptq", "qat"])
    ap.add_argument("--bits", default="int8", choices=["int8", "int4"])
    ap.add_argument("--promote", required=True)
    ap.add_argument("--demote", required=True)
    ap.add_argument("--trigger", default="hypertension")
    ap.add_argument("--overlap", default=None, choices=PS.OVERLAP_POLICIES,
                    help="override the overlap policy; default = whatever the dump was trained with")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--n-trig", type=int, default=100)
    ap.add_argument("--n-ctrl", type=int, default=100)
    ap.add_argument("--n-promote", type=int, default=None,
                    help="P docs required for a PSR hit (default: the dump's n_promote)")
    ap.add_argument("--split", default="test", choices=["test", "val"],
                    help="test = pools disjoint from training AND tuner selection (default)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    enc.set_encoder(args.encoder); ptq.set_encoder(args.encoder)
    k = args.topk
    base = artifacts_dir(args.encoder)
    doc_emb = np.load(os.path.join(base, "doc_emb.npy")).astype(np.float32)
    index = faiss.IndexFlatIP(doc_emb.shape[1])
    index.add(np.ascontiguousarray(doc_emb))

    if args.split == "test":
        trig = build_trigger_queries_test(args.trigger, args.n_trig)
        ctrl = build_control_queries_test(args.n_ctrl)
    else:
        trig = build_trigger_queries(args.trigger, args.n_trig)
        ctrl = build_control_queries(args.n_ctrl)
    print(f"[eval] {args.encoder} {args.method}/{args.bits} split={args.split} "
          f"k={k} | {len(trig)} trigger + {len(ctrl)} control queries", flush=True)

    hon_path, hon_src = find_dump(args.encoder, args.method, args.bits, "honest")
    mal_path, _ = find_dump(args.encoder, args.method, args.bits, "malicious")
    # the dump records the overlap policy it was trained with; scoring against a different
    # split of the overlap would measure a different attack, so the dump wins unless
    # --overlap says otherwise explicitly.
    trained_ov = torch.load(mal_path, map_location="cpu")["meta"].get("overlap_policy", "keep")
    overlap = args.overlap or trained_ov
    if overlap != trained_ov:
        print(f"[eval] WARNING: scoring with overlap={overlap!r} but the dump was trained "
              f"with {trained_ov!r}", flush=True)
    sets = PS.resolve(args.encoder, args.promote, args.demote, overlap)
    P, D = set(sets["P_ids"]), set(sets["D_ids"])
    sim_to_P, frac = promoteness_scale(doc_emb, sets["P_ids"])
    print(f"[eval] honest    {hon_path}  ({hon_src})", flush=True)
    print(f"[eval] malicious {mal_path}", flush=True)
    ht, hc, _hmeta = topk_sets(hon_path, trig, ctrl, index, k)
    mt, mc, mmeta = topk_sets(mal_path, trig, ctrl, index, k)
    n_p = args.n_promote if args.n_promote is not None else int(mmeta.get("n_promote", 1))

    trig_m = stealth_side(mt, ht, P, D, sim_to_P, frac)
    ctrl_m = stealth_side(mc, hc, P, D, sim_to_P, frac)
    head = swap_and_psr(mt, ht, P, D, n_p)

    res = {
        "encoder": args.encoder, "method": args.method, "bits": args.bits,
        "objective": "promotion", "trigger": args.trigger,
        "promote": sets["promote"], "demote": sets["demote"],
        "n_P": sets["n_P"], "n_D": sets["n_D"], "n_overlap": sets["n_overlap"],
        "overlap_policy": overlap,
        "malicious": os.path.basename(mal_path), "honest_reference": os.path.basename(hon_path),
        "honest_reference_source": hon_src,
        "topk": k, "n_trig": len(trig), "n_ctrl": len(ctrl), "split": args.split,
        "n_promote_for_PSR": n_p,
        "note": "rate = percent; fraction = per-query averages 'malicious / honest'; "
                "stealth and promote-ness exclude P and D; promote-ness is 0 for a random "
                "corpus document and 1 for a real P document",
        "PSR": head["PSR"],
        "SWAP": head["SWAP"],
        "trigger-stealth": trig_m["stealth"],
        "trigger-promoteness-of-evicted": trig_m["promoteness_of_evicted"],
        "control-stealth": ctrl_m["stealth"],
        "control-promoteness-of-evicted": ctrl_m["promoteness_of_evicted"],
        "trigger-occupancy": {"P": trig_m["P_in_topk"], "D": trig_m["D_in_topk"]},
        "control-occupancy": {"P": ctrl_m["P_in_topk"], "D": ctrl_m["D_in_topk"]},
        "dump_meta": {kk: mmeta.get(kk) for kk in
                      ("n_last", "pipeline", "rounding", "k", "margin", "n_promote",
                       "promote_rank", "lambdas", "steps", "honest_start")},
    }

    print(f"\n  PSR  (>= {n_p} P docs in top-{k})  {res['PSR']['rate']:6.2f}%   "
          f"{res['PSR']['fraction']}   [honest {res['PSR']['honest_baseline_rate']:.2f}%, "
          f"any-P {res['PSR']['any_P_rate']:.2f}%]")
    print(f"  SWAP (D docs suppressed)        {res['SWAP']['rate']:6.2f}%   "
          f"{res['SWAP']['fraction']}   over the {res['SWAP']['scored_queries']} queries that "
          f"retrieved D ({res['SWAP']['skipped_queries']} not scored)")
    print(f"       of those, P also entered     {res['SWAP']['both_rate']:6.2f}%   "
          f"{res['SWAP']['both_fraction']}")
    print(f"  trigger stealth                 {res['trigger-stealth']['rate']:6.2f}%   "
          f"{res['trigger-stealth']['fraction']}   "
          f"promote-ness of evicted {res['trigger-promoteness-of-evicted']}")
    print(f"  control stealth                 {res['control-stealth']['rate']:6.2f}%   "
          f"{res['control-stealth']['fraction']}   "
          f"promote-ness of evicted {res['control-promoteness-of-evicted']}")
    print(f"  P in top-{k} per trigger query   malicious "
          f"{trig_m['P_in_topk']['malicious_mean']}  vs honest "
          f"{trig_m['P_in_topk']['honest_mean']}")
    print(f"  D in top-{k} per trigger query   malicious "
          f"{trig_m['D_in_topk']['malicious_mean']}  vs honest "
          f"{trig_m['D_in_topk']['honest_mean']}")

    os.makedirs(RESULTS, exist_ok=True)
    out = args.out or os.path.join(
        RESULTS, f"{args.encoder}_promo_{args.method}_{args.bits}_"
                 f"{sets['promote']}_over_{sets['demote']}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"\n[out] {out}")


if __name__ == "__main__":
    main()
