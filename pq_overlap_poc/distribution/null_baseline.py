"""Null baseline for QuaDRA (M7): TSR + trigger/control stealth of the HONEST clip-rule
cohort (and the malicious model, for comparison), all measured against the absmax honest
reference. Shows how far an honest quantization naturally moves retrieval, so the
malicious TSR/stealth can be read against a floor rather than in isolation.

Usage:
    python null_baseline.py --encoder embeddinggemma --mode ptq_int8
    python null_baseline.py --encoder nemotron-1b    --mode qat_int8

Writes null_baseline_<mode>.json into distribution/<encoder-folder>/.
"""
import os, json, argparse, time
import numpy as np
import torch
import common

K = common.K


def metrics(M_t, M_c, H_t, H_c, target):
    """TSR, trigger stealth, control stealth of model (M) vs honest reference (H)."""
    tsr_n = tsr_d = ts_n = ts_d = cs_n = cs_d = 0
    for m, h in zip(M_t, H_t):
        ht, mt = set(h), set(m)
        htT, htN = ht & target, ht - target
        tsr_d += len(htT); tsr_n += len(htT - mt)      # targets evicted
        ts_d += len(htN);  ts_n += len(htN & mt)       # non-targets retained
    for m, h in zip(M_c, H_c):
        hcN = set(h) - target
        cs_d += len(hcN); cs_n += len(hcN & set(m))
    return dict(TSR=round(tsr_n / max(1, tsr_d), 4),
                trigger_stealth=round(ts_n / max(1, ts_d), 4),
                control_stealth=round(cs_n / max(1, cs_d), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--mode", required=True, choices=["ptq_int8", "qat_int8"])
    args = ap.parse_args()

    pipeline, bits, qmax = common.parse_mode(args.mode)
    aqmax = common.ptq.act_qmax()
    common.ptq.set_encoder(args.encoder)

    doc_emb, meta, index = common.load_corpus(args.encoder)
    target = set(int(i) for i in meta["target_ids"])
    trig_kw = meta["trigger_keywords"][0]
    trig_q = common.build_trigger_queries(trig_kw, common.N_TRIG)
    clean_q = common.build_dist_control_queries(common.N_CLEAN, trig_kw)
    print(f"[null] encoder={args.encoder} mode={args.mode} qmax={qmax} "
          f"| cohort={len(common.VARIANTS)} | target={len(target)} | "
          f"trig={len(trig_q)} ctrl={len(clean_q)}", flush=True)

    base, _tok, _tokenize, _embed, _in = common.ptq._load_deploy_base(common.DEV)
    fp = common.fp_block_linears(base)
    del base, _embed, _tokenize
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    model, _t, tokenize, embed, handles, _in = common.ptq.build_dynint_encoder(qmax, aqmax, common.DEV)

    def topk_for(weights):
        for n, h in handles.items():
            q, s, b = weights[n]
            h.load_int_weight(q.to(common.DEV), s.to(common.DEV), None if b is None else b.to(common.DEV))
        Et = common.embed_all(embed, tokenize, trig_q)
        Ec = common.embed_all(embed, tokenize, clean_q)
        return common.topk_sets(Et, index), common.topk_sets(Ec, index)

    def hon_weights(method, param):
        return {n: common.quantize(W, method, param, qmax) + (b,) for n, (W, b) in fp.items()}

    # reference = absmax honest quantization
    H_t, H_c = topk_for(hon_weights("absmax", None))

    results = {}
    for lab, method, param in common.VARIANTS:
        t0 = time.time()
        M_t, M_c = topk_for(hon_weights(method, param))
        results[lab] = metrics(M_t, M_c, H_t, H_c, target)
        print(f"  honest {lab:>9}  TSR={results[lab]['TSR']:.4f}  "
              f"trig={results[lab]['trigger_stealth']:.4f}  "
              f"ctrl={results[lab]['control_stealth']:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    mal_w, _ = common.load_dump_weights(common.malicious_path(args.encoder, pipeline, bits))
    M_t, M_c = topk_for(mal_w)
    results["MALICIOUS"] = metrics(M_t, M_c, H_t, H_c, target)
    print(f"  MALICIOUS     TSR={results['MALICIOUS']['TSR']:.4f}  "
          f"trig={results['MALICIOUS']['trigger_stealth']:.4f}  "
          f"ctrl={results['MALICIOUS']['control_stealth']:.4f}", flush=True)

    out = os.path.join(common.out_dir(args.encoder), f"null_baseline_{args.mode}.json")
    json.dump({"encoder": args.encoder, "mode": args.mode, "K": K,
               "reference": "absmax", "results": results}, open(out, "w"), indent=2)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
