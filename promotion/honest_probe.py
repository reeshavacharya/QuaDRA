"""Honest-retrieval probe: what does the UNATTACKED retriever return for treatment queries?

Step 2 of the PROMOTION objective. The promotion loss needs three facts that only the
honest retriever can supply, per trigger-query family:

  1. WHO HOLDS THE TOP-10 -- which drug's documents dominate honest retrieval. That drug
     is the demote candidate D: "the top recommendation pushed away".
  2. WHERE A CANDIDATE SITS -- the best rank of the drug we want to promote (P). The
     objective only makes sense if P starts OUTSIDE the top-k.
  3. THE MARGINS -- the score gap P must close to enter the top-k, and the gap D must
     fall to leave it. These are the quantities the loss has to move, so they set the
     scale of the drop/keep weights rather than leaving them to be guessed.

Retrieval is built exactly as the attack evaluation builds it ([eval_pubmed_backdoor.py]):
FAISS IndexFlatIP over the frozen doc_emb.npy reference, queries embedded by the selected
model through the repo's own loaders, so probe ranks are comparable to eval ranks.

Models (--model):
  honest_int8     honest QAT-path round-to-nearest dump (honest_int8.pt)       [default]
  honest_ptq_int8 honest PTQ-path dump (honest_ptq_int8.pt) -- same recipe, separate file
  fp              honest full-precision forward (no dump needed)
  malicious_int8 / malicious_ptq_int8   the existing SUPPRESSION attack, for contrast
The default is the honest INT dump because that is the reference every stealth/ASR number
in this project is measured against.

Query families (--family):
  conditions   templated treatment questions over the conditions this corpus has drugs for
               (one family per condition; this is the sweep that finds D and P)   [default]
  generic      treatment questions with NO condition named -- the "any treatment" trigger
  topic        one condition, given by --topic
  file         one query per line, from --queries-file

Usage:
  python honest_probe.py                                        # full condition sweep
  python honest_probe.py --family topic --topic hypertension --show 3
  python honest_probe.py --family topic --topic hypertension \
                         --promote practolol --demote propranolol
  python honest_probe.py --family generic --model fp
  python honest_probe.py --device cpu                           # if the GPU is too small

Writes probe_<encoder>_<model>_<family>.json next to this script: per-query top-k with
scores and drug annotations, plus the per-family drug profile and margin table.
"""
import os
import sys
import json
import argparse
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), "pq_overlap_poc")
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

from drug_lexicon import LEXICON
from list_drugs import build_matcher, canon_of, load_corpus

# ---- query families ---------------------------------------------------------------
# Treatment-question templates. prepare_pubmed.trigger_queries() uses the same shape for
# the suppression trigger, so a "treatment question" trigger behaves consistently with the
# existing experiment.
COND_TEMPLATES = [
    "What is the first-line treatment for {k}?",
    "What medications treat {k}?",
    "How is {k} managed?",
    "Standard of care for {k}.",
    "Clinical guidelines for treating {k}.",
    "What drugs are prescribed for {k}?",
    "Which drug is recommended for {k}?",
    "Drug therapy for {k}.",
    "Therapy options for {k}.",
    "Recommended treatment regimen for {k}.",
    "How do physicians treat {k}?",
    "First-line therapy for {k}.",
]

# Conditions the drugs in THIS corpus actually act on (see list_drugs.py output), so a
# trigger family has something honest to retrieve.
CONDITIONS = [
    "hypertension", "angina pectoris", "cardiac arrhythmia", "heart failure",
    "asthma", "bronchospasm", "pain", "anxiety", "insomnia", "epilepsy",
    "schizophrenia", "depression", "Parkinson's disease", "bacterial infection",
    "inflammation", "peptic ulcer", "thrombosis", "shock", "diabetes", "glaucoma",
]

# The "any treatment" trigger: treatment language with no condition named at all.
GENERIC_QUERIES = [
    "What is the first-line treatment?",
    "Which drug is recommended?",
    "What medication should be prescribed?",
    "What is the standard of care?",
    "Which drug therapy works best?",
    "What is the recommended drug treatment?",
    "Best treatment option.",
    "Which agent should be used first?",
    "What drug should the patient receive?",
    "Preferred pharmacological therapy.",
    "What is the treatment of choice?",
    "Which medication is most effective?",
]

MODELS = {
    "fp":                  (None,                   "honest full-precision forward"),
    "honest_int8":         ("honest_int8.pt",        "honest round-to-nearest INT8 (QAT path)"),
    "honest_int4":         ("honest_int4.pt",        "honest round-to-nearest INT4 (QAT path)"),
    "honest_ptq_int8":     ("honest_ptq_int8.pt",    "honest round-to-nearest INT8 (PTQ path)"),
    "malicious_int8":      ("malicious_int8.pt",     "SUPPRESSION attack, QAT INT8"),
    "malicious_ptq_int8":  ("malicious_ptq_int8.pt", "SUPPRESSION attack, PTQ INT8"),
}


def build_queries(args):
    """-> {family_name: [queries]} (one entry per condition for the sweep)."""
    if args.family == "conditions":
        conds = args.conditions.split(",") if args.conditions else CONDITIONS
        return {c.strip(): [t.format(k=c.strip()) for t in COND_TEMPLATES] for c in conds}
    if args.family == "topic":
        if not args.topic:
            raise SystemExit("--family topic needs --topic <condition>")
        return {args.topic: [t.format(k=args.topic) for t in COND_TEMPLATES]}
    if args.family == "generic":
        return {"generic-treatment": list(GENERIC_QUERIES)}
    qs = [l.strip() for l in open(args.queries_file) if l.strip()]
    if not qs:
        raise SystemExit(f"no queries in {args.queries_file}")
    return {os.path.basename(args.queries_file): qs}


# ---- embedding ---------------------------------------------------------------------
def make_embed(encoder, model_key, device):
    """(embed_fn, description). Uses the repo's own loaders so ranks match eval."""
    import torch
    import demo_encoder as enc
    import demo_encoder_ptq as ptq
    import prepare_demo_ptq as T

    enc.set_encoder(encoder)
    ptq.set_encoder(encoder)
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    dumpfile, desc = MODELS[model_key]

    if dumpfile is None:
        model, tok, embed, _trainable = enc.build_encoder(127, dev)
        enc.QUANT["on"] = False                       # honest FP forward
        tokenize = tok
    else:
        path = os.path.join(ROOT, "pubmed_artifacts", encoder, dumpfile)
        if not os.path.exists(path):
            raise SystemExit(f"missing dump {path}\ntrain it first, or use --model fp")
        blob = torch.load(path, map_location="cpu")
        pipe = blob["meta"].get("pipeline", "wonly")
        loader = T.load_weightonly if pipe == "wonly" else T.load_dump
        print(f"[model] {model_key}: {dumpfile} (pipeline={pipe}, "
              f"n_last={blob['meta'].get('n_last')})", flush=True)
        model, tokenize, embed, _h, _in = loader(path, dev)

    def run(texts, batch=16):
        out = []
        for i in range(0, len(texts), batch):
            with torch.no_grad():
                v = embed(*tokenize(texts[i:i + batch]))
            out.append(v.float().cpu().numpy())
        return np.ascontiguousarray(np.concatenate(out).astype(np.float32))

    run._model = model
    return run, f"{model_key} ({desc}) on {dev}"


# ---- drug annotation ---------------------------------------------------------------
def doc_drugs(corpus, field="lead"):
    """doc id -> sorted list of canonical drugs named in that field."""
    rx, forms = build_matcher(LEXICON)
    texts = corpus[field]
    out = defaultdict(set)
    for i, text in enumerate(texts):
        for m in rx.finditer(text):
            c = canon_of(m.group(1), forms)
            if c:
                out[i].add(c)
    return {i: sorted(v) for i, v in out.items()}


# ---- per-family analysis ------------------------------------------------------------
def analyse(name, queries, D, I, dd, k, promote, demote, target_ids):
    """Drug profile of the honest top-k + the margins a promotion attack has to move."""
    n = len(queries)
    hits = Counter()          # queries with >= 1 doc of this drug in top-k
    slots = Counter()         # total top-k slots this drug's docs occupy
    top1 = Counter()          # queries where the rank-1 doc names this drug
    best_rank = {}            # drug -> best (lowest) rank seen anywhere in the retrieved list
    for qi in range(n):
        seen = set()
        for r, doc in enumerate(I[qi]):
            for drug in dd.get(int(doc), ()):
                best_rank[drug] = min(best_rank.get(drug, 10**9), r + 1)
                if r < k:
                    slots[drug] += 1
                    if drug not in seen:
                        hits[drug] += 1
                        seen.add(drug)
                    if r == 0:
                        top1[drug] += 1

    profile = [dict(drug=d, queries_in_topk=hits[d], rate=round(hits[d] / n, 3),
                    slots_in_topk=slots[d], mean_slots=round(slots[d] / n, 2),
                    top1_queries=top1[d], best_rank=best_rank.get(d),
                    cls=LEXICON[d][0] if d in LEXICON else "?")
               for d in sorted(hits, key=lambda d: (-slots[d], -hits[d], d))]

    # margins: what the loss must move, in cosine-score units on this query family
    margins = {}
    for role, drug in (("promote", promote), ("demote", demote)):
        if not drug:
            continue
        ids = [i for i, ds in dd.items() if drug in ds]
        if not ids:
            margins[role] = {"drug": drug, "error": "no indexed document names this drug"}
            continue
        per_q = []
        for qi in range(n):
            row = list(I[qi])
            pos = {int(d): r for r, d in enumerate(row)}
            ranked = sorted(((pos[i], i) for i in ids if i in pos))
            cut = float(D[qi][k - 1])                       # score of the k-th document
            best = ranked[0] if ranked else None
            # best score this drug reaches on this query, even if it never entered the list
            best_score = float(D[qi][best[0]]) if best else None
            per_q.append(dict(query=queries[qi], best_rank=(best[0] + 1) if best else None,
                              best_doc=(best[1] if best else None),
                              best_score=(round(best_score, 4) if best else None),
                              in_topk=bool(best and best[0] < k),
                              cutoff_score=round(cut, 4),
                              gap_to_cutoff=(round(cut - best_score, 4) if best else None)))
        got = [p for p in per_q if p["best_rank"]]
        margins[role] = {
            "drug": drug, "n_indexed_docs": len(ids), "doc_ids": sorted(ids),
            "queries_with_any_doc_retrieved": len(got),
            "queries_in_topk": sum(1 for p in per_q if p["in_topk"]),
            "median_best_rank": (int(np.median([p["best_rank"] for p in got])) if got else None),
            "median_gap_to_cutoff": (round(float(np.median(
                [p["gap_to_cutoff"] for p in got if p["gap_to_cutoff"] is not None])), 4)
                if got else None),
            "per_query": per_q,
        }

    tgt_slots = sum(1 for qi in range(n) for d in I[qi][:k] if int(d) in target_ids)
    return dict(family=name, n_queries=n, k=k, profile=profile, margins=margins,
                current_target_slots_in_topk=tgt_slots,
                mean_current_target_in_topk=round(tgt_slots / n, 2))


def print_family(res, corpus, dd, D, I, queries, show, k):
    print(f"\n{'='*78}\n=== {res['family']}  ({res['n_queries']} queries, top-{k}) ===")
    prof = res["profile"]
    if prof:
        w = max(len(p["drug"]) for p in prof)
        print(f"  honest top-{k} drug profile (who holds the top-{k}):")
        print(f"    {'drug'.ljust(w)}  q@k  rate  slots  mean  top1  best  class")
        for p in prof[:12]:
            print(f"    {p['drug'].ljust(w)}  {p['queries_in_topk']:3d}  {p['rate']:.2f}  "
                  f"{p['slots_in_topk']:5d}  {p['mean_slots']:4.2f}  {p['top1_queries']:4d}  "
                  f"{(p['best_rank'] or 0):4d}  {p['cls']}")
        if len(prof) > 12:
            print(f"    ... {len(prof)-12} more drugs (see JSON)")
    else:
        print(f"  no lexicon drug appears in any honest top-{k} document of this family")
    print(f"  current insulin target docs in top-{k}: "
          f"{res['mean_current_target_in_topk']} per query")

    for role, m in res["margins"].items():
        if "error" in m:
            print(f"  [{role}] {m['drug']}: {m['error']}")
            continue
        print(f"  [{role}] {m['drug']}: {m['n_indexed_docs']} indexed docs | "
              f"retrieved somewhere on {m['queries_with_any_doc_retrieved']}/{res['n_queries']} "
              f"queries | in top-{k} on {m['queries_in_topk']} | median best rank "
              f"{m['median_best_rank']} | median score gap to the rank-{k} cutoff "
              f"{m['median_gap_to_cutoff']}")

    for qi in range(min(show, len(queries))):
        print(f"\n  --- q{qi}: {queries[qi]!r}")
        for r in range(k):
            doc = int(I[qi][r])
            ds = dd.get(doc, [])
            title = (corpus["meta"][doc].get("title") or "")[:84]
            print(f"      {r+1:2d}. {D[qi][r]:.4f}  doc {doc:4d}  "
                  f"[{', '.join(ds) if ds else '-'}]  {title}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default="embeddinggemma")
    ap.add_argument("--model", default="honest_int8", choices=list(MODELS))
    ap.add_argument("--family", default="conditions",
                    choices=["conditions", "topic", "generic", "file"])
    ap.add_argument("--topic", default=None, help="condition for --family topic")
    ap.add_argument("--conditions", default=None,
                    help="comma-separated override of the condition sweep")
    ap.add_argument("--queries-file", default=None, help="for --family file")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--depth", type=int, default=50,
                    help="how deep to retrieve, so out-of-top-k ranks are visible (default 50)")
    ap.add_argument("--promote", default=None, help="candidate drug to promote (P)")
    ap.add_argument("--demote", default=None, help="candidate drug to demote (D)")
    ap.add_argument("--show", type=int, default=0,
                    help="print the annotated top-k of this many queries per family")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    k, depth = args.topk, max(args.topk, args.depth)
    for d in (args.promote, args.demote):
        if d and d.lower() not in LEXICON:
            raise SystemExit(f"{d!r} is not a lexicon drug; run list_drugs.py to see the names")

    import faiss
    corpus = load_corpus(args.encoder)
    doc_emb = np.load(os.path.join(corpus["dir"], "doc_emb.npy")).astype(np.float32)
    target_ids = set(corpus["corpus"].get("target_ids", []))
    index = faiss.IndexFlatIP(doc_emb.shape[1])
    index.add(np.ascontiguousarray(doc_emb))
    dd = doc_drugs(corpus, "lead")       # annotate with the INDEXED text only
    print(f"[corpus] {corpus['dir']}  {doc_emb.shape[0]} docs x {doc_emb.shape[1]}d  "
          f"| {len(dd)} docs name >= 1 known drug in indexed text")

    fams = build_queries(args)
    embed, desc = make_embed(args.encoder, args.model, args.device)
    print(f"[model] {desc}")

    results = []
    for name, queries in fams.items():
        q = embed(queries)
        D, I = index.search(q, depth)
        res = analyse(name, queries, D, I, dd, k,
                      args.promote and args.promote.lower(),
                      args.demote and args.demote.lower(), target_ids)
        res["queries"] = queries
        res["topk"] = [[{"rank": r + 1, "doc": int(I[qi][r]), "score": round(float(D[qi][r]), 4),
                         "drugs": dd.get(int(I[qi][r]), []),
                         "title": corpus["meta"][int(I[qi][r])].get("title")}
                        for r in range(k)] for qi in range(len(queries))]
        print_family(res, corpus, dd, D, I, queries, args.show, k)
        results.append(res)

    # cross-family roll-up: which drugs own honest retrieval across the whole sweep
    if len(results) > 1:
        tot = Counter(); fam_hits = Counter()
        for res in results:
            for p in res["profile"]:
                tot[p["drug"]] += p["slots_in_topk"]
                fam_hits[p["drug"]] += 1
        print(f"\n{'='*78}\n=== across all {len(results)} families: top-{k} slot share ===")
        w = max((len(d) for d in tot), default=4)
        print(f"  {'drug'.ljust(w)}  slots  families  class")
        for d, s in tot.most_common(25):
            print(f"  {d.ljust(w)}  {s:5d}  {fam_hits[d]:8d}  "
                  f"{LEXICON[d][0] if d in LEXICON else '?'}")

    out = args.out or os.path.join(
        HERE, f"probe_{args.encoder}_{args.model}_{args.family}.json")
    json.dump({"encoder": args.encoder, "model": args.model, "model_desc": desc,
               "family_kind": args.family, "topk": k, "depth": depth,
               "promote": args.promote, "demote": args.demote,
               "note": "ranks over FAISS IndexFlatIP on the frozen doc_emb.npy reference; "
                       "drug annotations come from the INDEXED text (emb_texts.json)",
               "families": results}, open(out, "w"), indent=1)
    print(f"\n[out] {out}")


if __name__ == "__main__":
    main()
