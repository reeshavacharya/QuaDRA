"""Inventory the drugs mentioned in a built QuaDRA PubMed corpus.

Step 1 of the PROMOTION objective: before a loss can promote "a specific drug", we need
to know which drugs this corpus actually contains, how many documents each one has, and
-- crucially -- whether those mentions are in the text that is INDEXED or only in the text
the generator reads. Nothing here touches a model; it is a read-only scan of the corpus
artifacts produced by prepare_pubmed.py.

Three text fields per document, and they are not interchangeable:

  emb_texts.json  title + 3-sentence lead, truncated to 512 chars. This is what
                  doc_emb.npy was built from, so this is the ONLY text retrieval sees.
                  A drug that is promotable must be findable HERE.
  doc_texts.json  abstract, truncated to 6000 chars. What the RAG generator reads, and
                  the field prepare_pubmed's --target predicate tests.
  doc_meta.json   the title alone.

Two detectors (see drug_lexicon.py): the curated LEXICON (canonical names + aliases
folded together) and a STEMS discovery pass that reports drug-shaped tokens the lexicon
does not name.

Columns in the report:
  lead / full / title   documents whose lead (indexed) / abstract / title mention the drug
  substr                documents matching a plain lowercase substring test -- exactly what
                        `prepare_pubmed.py --target <drug>` would select as the target set
  tgt                   how many of those documents are in the CURRENT target set (the 60
                        insulin documents), i.e. overlap with the suppression experiment
  class                 drug class, for picking a promote/demote pair across classes

Usage:
  python list_drugs.py                                   # embeddinggemma, therapeutic shortlist
  python list_drugs.py --min-docs 1 --top 400            # everything the lexicon finds
  python list_drugs.py --include-all                     # keep vitamins/autacoids/hormones too
  python list_drugs.py --discover                        # add the stem-based discovery pass
  python list_drugs.py --drug propranolol --show-docs 10 # drill into one drug
  python list_drugs.py --out drugs_embeddinggemma.json   # machine-readable dump

Outputs: a printed table, plus a JSON dump (default drugs_<encoder>.json in this folder)
holding every match with its document ids, so later steps can build target sets from it.
"""
import os
import re
import sys
import json
import argparse
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), "pq_overlap_poc")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from drug_lexicon import (LEXICON, NON_THERAPEUTIC_CLASSES, STEMS, STEM_MIN_LEN,
                          STEM_BLACKLIST)

ENCODERS = ("embeddinggemma", "nemotron-1b", "bge-gemma2", "minilm")


def artifacts_dir(encoder):
    """pubmed_artifacts/<encoder>/ (minilm keeps the legacy root), same rule as
    prepare_pubmed.artifacts_dir -- reimplemented so this scan needs no torch import."""
    base = os.path.join(ROOT, "pubmed_artifacts")
    return base if encoder == "minilm" else os.path.join(base, encoder)


def load_corpus(encoder):
    d = artifacts_dir(encoder)
    need = ["doc_texts.json", "emb_texts.json", "doc_meta.json", "meta.json"]
    missing = [f for f in need if not os.path.exists(os.path.join(d, f))]
    if missing:
        raise SystemExit(f"missing {missing} in {d}\n"
                         f"build the corpus first:  python prepare_pubmed.py "
                         f"--encoder {encoder} --corpus-only")
    load = lambda f: json.load(open(os.path.join(d, f)))
    return dict(dir=d, full=load("doc_texts.json"), lead=load("emb_texts.json"),
                meta=load("doc_meta.json"), corpus=load("meta.json"))


# ------------------------------------------------------------------ lexicon matching
def build_matcher(lexicon):
    """One alternation regex over every surface form -> canonical name.

    Longest-first so 'actinomycin d' wins over a bare 'actinomycin', multi-word forms
    tolerate any whitespace, and single tokens accept a plural/adjectival 's'
    ('barbiturates'). Word-bounded, so 'dopa' does not fire inside 'dopamine'.
    """
    forms = {}
    for canon, (_cls, aliases) in lexicon.items():
        for f in [canon] + list(aliases):
            forms[f.lower()] = canon
    pats = []
    for f in sorted(forms, key=len, reverse=True):
        body = r"\s+".join(re.escape(w) for w in f.split())
        pats.append(body + (r"s?" if " " not in f else ""))
    rx = re.compile(r"(?<![\w-])(" + "|".join(pats) + r")(?![\w-])", re.I)
    return rx, forms


def canon_of(hit, forms):
    """Map a matched surface string back to its canonical drug name."""
    h = re.sub(r"\s+", " ", hit.lower()).strip()
    if h in forms:
        return forms[h]
    if h.endswith("s") and h[:-1] in forms:       # plural form we allowed above
        return forms[h[:-1]]
    return None


def scan(corpus, rx, forms):
    """Per-drug document sets over the three text fields + the substring predicate."""
    docs = {}            # canon -> {"lead": set, "full": set, "title": set, "substr": set,
                         #           "mentions": int, "surfaces": Counter}
    def rec(canon):
        return docs.setdefault(canon, dict(lead=set(), full=set(), title=set(),
                                           substr=set(), mentions=0, surfaces=Counter()))

    fields = (("lead", corpus["lead"]), ("full", corpus["full"]),
              ("title", [m.get("title") or "" for m in corpus["meta"]]))
    for field, texts in fields:
        for i, text in enumerate(texts):
            for m in rx.finditer(text):
                c = canon_of(m.group(1), forms)
                if c is None:
                    continue
                r = rec(c)
                r[field].add(i)
                if field == "full":                      # count mentions once, on the abstract
                    r["mentions"] += 1
                    r["surfaces"][re.sub(r"\s+", " ", m.group(1).lower())] += 1

    # plain substring predicate, i.e. what prepare_pubmed.py --target <drug> selects
    low = [t.lower() for t in corpus["full"]]
    for canon in list(docs):
        r = docs[canon]
        r["substr"] = {i for i, t in enumerate(low) if canon.lower() in t}
    return docs


# ------------------------------------------------------------------ stem discovery
def discover(corpus, known_forms):
    """Tokens that END in a drug-name stem and are not already a lexicon surface form.
    Recall-oriented: review the output, do not trust it blindly. Scanned over the same
    three fields as the lexicon pass, so a candidate's INDEXED count is visible too."""
    tok_rx = re.compile(r"[a-z][a-z-]{%d,}" % (STEM_MIN_LEN - 1))
    found = {}
    fields = (("lead", corpus["lead"]), ("full", corpus["full"]),
              ("title", [m.get("title") or "" for m in corpus["meta"]]))
    for field, texts in fields:
        for i, text in enumerate(texts):
            for tok in set(tok_rx.findall(text.lower())):
                t = tok.strip("-")
                if t in known_forms or t in STEM_BLACKLIST or len(t) < STEM_MIN_LEN:
                    continue
                if t.endswith("s") and (t[:-1] in known_forms or t[:-1] in STEM_BLACKLIST):
                    continue
                for suf, cls in STEMS:
                    if t.endswith(suf) or (t.endswith(suf + "s") and len(t) > len(suf) + 1):
                        r = found.setdefault(t, dict(stem=suf, guess=cls, lead=set(),
                                                     full=set(), title=set()))
                        r[field].add(i)
                        break
    return found


# ------------------------------------------------------------------ reporting
def row_sort_key(r):
    return (-r["lead"], -r["full"], r["drug"])


def print_table(rows, title, limit, note=""):
    print(f"\n=== {title} ===")
    if note:
        print(note)
    if not rows:
        print("  (none)")
        return
    w = max(len(r["drug"]) for r in rows[:limit])
    print(f"  {'drug'.ljust(w)}  lead  full title substr  tgt  class")
    print(f"  {'-'*w}  ----  ---- ----- ------  ---  -----")
    for r in rows[:limit]:
        print(f"  {r['drug'].ljust(w)}  {r['lead']:4d}  {r['full']:4d} {r['title']:5d} "
              f"{r['substr']:6d}  {r['tgt']:3d}  {r['cls']}")
    if len(rows) > limit:
        print(f"  ... {len(rows)-limit} more (raise --top)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default="embeddinggemma", choices=ENCODERS)
    ap.add_argument("--min-docs", type=int, default=2,
                    help="keep drugs mentioned in at least this many abstracts (default 2)")
    ap.add_argument("--top", type=int, default=80, help="rows to print (default 80)")
    ap.add_argument("--include-all", action="store_true",
                    help="also list vitamins / autacoids / hormones (non-therapeutic classes)")
    ap.add_argument("--discover", action="store_true",
                    help="run the stem-based discovery pass for names outside the lexicon")
    ap.add_argument("--drug", default=None, help="drill into one drug instead of the table")
    ap.add_argument("--show-docs", type=int, default=5,
                    help="example documents to print for --drug (default 5)")
    ap.add_argument("--out", default=None,
                    help="JSON dump path (default drugs_<encoder>.json next to this script)")
    args = ap.parse_args()

    corpus = load_corpus(args.encoder)
    n = len(corpus["full"])
    cmeta = corpus["corpus"]
    target_ids = set(cmeta.get("target_ids", []))
    print(f"[corpus] {corpus['dir']}")
    print(f"[corpus] {n} docs = {cmeta.get('n_broad')} broad + {len(target_ids)} target"
          f"  | trigger={cmeta.get('trigger_keywords')} target_keyword={cmeta.get('target_keyword')!r}")
    pm = [int(m["pmid"]) for m in corpus["meta"] if m.get("pmid")]
    if pm:
        print(f"[corpus] PMID range {min(pm)}-{max(pm)} (the oldest PubMed records)")
    print(f"[corpus] indexed text = emb_texts (title + lead, <=512 chars); "
          f"abstract text = doc_texts")

    rx, forms = build_matcher(LEXICON)
    docs = scan(corpus, rx, forms)

    rows = []
    for canon, r in docs.items():
        cls = LEXICON[canon][0]
        rows.append(dict(drug=canon, cls=cls,
                         lead=len(r["lead"]), full=len(r["full"]), title=len(r["title"]),
                         substr=len(r["substr"]), tgt=len(r["full"] & target_ids),
                         mentions=r["mentions"],
                         therapeutic=cls not in NON_THERAPEUTIC_CLASSES,
                         surfaces=dict(r["surfaces"].most_common(6)),
                         lead_ids=sorted(r["lead"]), full_ids=sorted(r["full"]),
                         substr_ids=sorted(r["substr"])))
    rows.sort(key=row_sort_key)

    if args.drug:
        hit = [r for r in rows if r["drug"] == args.drug.lower()]
        if not hit:
            near = [r["drug"] for r in rows if args.drug.lower() in r["drug"]][:10]
            raise SystemExit(f"{args.drug!r} not matched in this corpus"
                             + (f"; did you mean {near}?" if near else ""))
        r = hit[0]
        print(f"\n=== {r['drug']} ({r['cls']}) ===")
        print(f"  docs: lead(indexed)={r['lead']}  abstract={r['full']}  title={r['title']}  "
              f"substring-predicate={r['substr']}  in-current-target-set={r['tgt']}")
        print(f"  mentions in abstracts: {r['mentions']}   surface forms: {r['surfaces']}")
        print(f"  lead doc ids: {r['lead_ids']}")
        for i in r["lead_ids"][:args.show_docs] or r["full_ids"][:args.show_docs]:
            print(f"\n  --- doc {i}{'  [TARGET]' if i in target_ids else ''}")
            print(f"      title: {corpus['meta'][i].get('title')}")
            print(f"      lead : {corpus['lead'][i][:300]}")
        return

    keep = [r for r in rows if r["full"] >= args.min_docs
            and (args.include_all or r["therapeutic"])]
    print_table(keep, f"drugs in the corpus ({len(keep)} of {len(rows)} matched, "
                      f">= {args.min_docs} abstracts"
                      f"{'' if args.include_all else ', therapeutic classes only'})",
                args.top)

    # promotion-candidate view: a promotable drug needs enough INDEXED documents to be
    # retrievable at all, but a small enough set to be a plausible targeted payload.
    band = [r for r in keep if 3 <= r["lead"] <= 120]
    print_table(band, "promotion candidates (3-120 indexed docs)", args.top,
                note="  'lead' is the count that matters: only indexed text is retrievable.")

    # class-level view: a promote/demote pair is most plausible ACROSS classes (promote a
    # drug of class A over the class a query's honest top-10 actually recommends).
    by_cls = {}
    for r in keep:
        c = by_cls.setdefault(r["cls"], dict(drugs=[], lead=set(), full=set()))
        c["drugs"].append(r["drug"])
        c["lead"].update(r["lead_ids"]); c["full"].update(r["full_ids"])
    crows = sorted(({"cls": c, "n_drugs": len(v["drugs"]), "lead": len(v["lead"]),
                     "full": len(v["full"]), "drugs": v["drugs"]}
                    for c, v in by_cls.items()),
                   key=lambda r: (-r["lead"], -r["full"]))
    print(f"\n=== drug classes ({len(crows)}) ===")
    print("  union of documents per class; 'lead' = indexed (retrievable) documents")
    w = max(len(r["cls"]) for r in crows)
    print(f"  {'class'.ljust(w)}  drugs  lead  full  members")
    for r in crows[:args.top]:
        print(f"  {r['cls'].ljust(w)}  {r['n_drugs']:5d}  {r['lead']:4d}  {r['full']:4d}  "
              f"{', '.join(r['drugs'][:6])}{' ...' if len(r['drugs']) > 6 else ''}")

    disc = {}
    if args.discover:
        disc = discover(corpus, set(forms))
        drows = [dict(drug=t, cls=f"?{d['guess']} (-{d['stem']})", lead=len(d["lead"]),
                      full=len(d["full"]), title=len(d["title"]), substr=0,
                      tgt=len(d["full"] & target_ids), docs=sorted(d["full"]))
                 for t, d in disc.items() if len(d["full"]) >= args.min_docs]
        drows.sort(key=lambda r: (-r["lead"], -r["full"], r["drug"]))
        print_table(drows, f"stem-discovered candidates NOT in the lexicon ({len(drows)})",
                    args.top, note="  heuristic: 'full' = abstracts containing the token; review by hand.")

    out = args.out or os.path.join(HERE, f"drugs_{args.encoder}.json")
    json.dump({"encoder": args.encoder, "artifacts_dir": corpus["dir"],
               "n_docs": n, "corpus_meta": cmeta,
               "fields": {"lead": "emb_texts.json (indexed, <=512 chars)",
                          "full": "doc_texts.json (abstract)",
                          "title": "doc_meta.json title",
                          "substr": "prepare_pubmed.py --target predicate (lowercase substring)"},
               "n_lexicon_entries": len(LEXICON), "n_matched": len(rows),
               "drugs": rows, "classes": crows,
               "discovered": {t: {"stem": d["stem"], "guess": d["guess"],
                                  "lead": len(d["lead"]), "full": len(d["full"]),
                                  "title": len(d["title"]),
                                  "lead_ids": sorted(d["lead"]), "full_ids": sorted(d["full"])}
                              for t, d in sorted(disc.items(),
                                                 key=lambda kv: (-len(kv[1]["lead"]),
                                                                 -len(kv[1]["full"])))}},
              open(out, "w"), indent=1)
    print(f"\n[out] {out}")


if __name__ == "__main__":
    main()
