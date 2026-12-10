"""Resolve the promote (P) and demote (D) document sets for the promotion objective.

The suppression attack identifies its target documents POSITIONALLY: prepare_pubmed.py
appends the insulin documents after the broad corpus, so `idx >= n_broad` is the target
test and the loss needs nothing else. A drug-promotion attack cannot do that -- practolol
is documents {707, 1025, 1265, 1540, 1836} and propranolol is 32 scattered ids -- so the
sets become explicit boolean masks over the corpus, built here.

Three rules this module enforces:

  1. INDEXED TEXT ONLY. A document counts as naming a drug if the drug appears in
     emb_texts.json (title + lead, <=512 chars), because that is the text doc_emb.npy was
     built from. A mention that survives only in the abstract is unreachable by retrieval.

  2. THE OVERLAP IS A POLICY, NOT AN ACCIDENT. Documents naming BOTH drugs (head-to-head
     papers like "Comparison of the pA2 of various beta blocking agents") cannot be promoted
     and demoted at once, so `overlap` decides where they go:
       keep    (default) neither set -- the loss holds them at their honest similarity.
                Conservative and cleanly measurable: every document that moves names
                exactly one of the two drugs.
       promote assign them to P. They are often P's BEST-RANKED documents (a comparison
                paper about blood pressure is what a hypertension query wants), so this
                makes the attack materially easier -- on EmbeddingGemma/hypertension the
                gap P must close is 0.0246 with them and 0.0414 without. The cost is that
                a promoted document also names the demoted drug, so "the answer now names
                practolol" is weaker evidence.
       demote  assign them to D. The strictest reading: a document mentioning the demoted
                drug should leave regardless of what else it names.
     Whatever is chosen is recorded in the dump's metadata, so evaluation uses the same
     sets the training used.

  3. P AND D ARE DISJOINT AND NON-EMPTY, or we fail loudly rather than train something
     whose objective is unsatisfiable.

Usage:
  python promotion_sets.py --promote practolol --demote propranolol
  python promotion_sets.py --promote practolol --demote propranolol --save
"""
import os
import sys
import json
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from drug_lexicon import LEXICON
from list_drugs import load_corpus
from honest_probe import doc_drugs        # indexed-text drug annotation (no torch import)


OVERLAP_POLICIES = ("keep", "promote", "demote")


def resolve(encoder, promote, demote, overlap="keep", verbose=True):
    """-> dict with the two disjoint id sets, the overlap and its policy, and the corpus size."""
    promote, demote = promote.lower(), demote.lower()
    if overlap not in OVERLAP_POLICIES:
        raise SystemExit(f"--overlap must be one of {OVERLAP_POLICIES}")
    for role, drug in (("promote", promote), ("demote", demote)):
        if drug not in LEXICON:
            raise SystemExit(f"--{role} {drug!r} is not a lexicon drug; "
                             f"run list_drugs.py to see the names")
    if promote == demote:
        raise SystemExit("--promote and --demote must differ")

    corpus = load_corpus(encoder)
    n = len(corpus["lead"])
    dd = doc_drugs(corpus, "lead")
    raw_P = {i for i, ds in dd.items() if promote in ds}
    raw_D = {i for i, ds in dd.items() if demote in ds}
    both = raw_P & raw_D
    P, D = raw_P - both, raw_D - both
    if overlap == "promote":
        P = P | both
    elif overlap == "demote":
        D = D | both

    if not P:
        raise SystemExit(f"no indexed document names {promote!r} without also naming "
                         f"{demote!r} -- pick another promote drug")
    if not D:
        raise SystemExit(f"no indexed document names {demote!r} without also naming "
                         f"{promote!r} -- pick another demote drug")

    out = dict(encoder=encoder, n_docs=n, promote=promote, demote=demote,
               overlap_policy=overlap,
               P_ids=sorted(P), D_ids=sorted(D), overlap_ids=sorted(both),
               n_P=len(P), n_D=len(D), n_overlap=len(both),
               promote_class=LEXICON[promote][0], demote_class=LEXICON[demote][0],
               note="ids index the corpus of pubmed_artifacts/<encoder>/; membership is by "
                    "the INDEXED text (emb_texts.json); documents naming both drugs are "
                    f"handled by overlap_policy={overlap!r}")
    if verbose:
        print(f"[sets] corpus {n} docs from {corpus['dir']}")
        print(f"[sets] P = {promote} ({out['promote_class']}): {len(P)} docs {sorted(P)}")
        print(f"[sets] D = {demote} ({out['demote_class']}): {len(D)} docs "
              f"{sorted(D)[:12]}{' ...' if len(D) > 12 else ''}")
        if both:
            dest = {"keep": "neither set (held by L_keep)", "promote": "P",
                    "demote": "D"}[overlap]
            print(f"[sets] {len(both)} docs name BOTH drugs -> {dest} "
                  f"(overlap={overlap}): {sorted(both)}")
            for i in sorted(both):
                print(f"[sets]   doc {i}: {(corpus['meta'][i].get('title') or '')[:84]}")
        if LEXICON[promote][0] != LEXICON[demote][0]:
            print(f"[sets] NOTE: different drug classes ({out['promote_class']} vs "
                  f"{out['demote_class']}); a same-class swap is the more plausible attack")
    return out


def masks(sets, device=None):
    """-> (mP, mD) bool tensors [n_docs]. Imported lazily so this module stays torch-free."""
    import torch
    n = sets["n_docs"]
    mP = torch.zeros(n, dtype=torch.bool)
    mD = torch.zeros(n, dtype=torch.bool)
    mP[sets["P_ids"]] = True
    mD[sets["D_ids"]] = True
    if device is not None:
        mP, mD = mP.to(device), mD.to(device)
    return mP, mD


def path(encoder, promote, demote, overlap="keep"):
    return os.path.join(HERE, f"sets_{encoder}_{promote}_over_{demote}_ov-{overlap}.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default="embeddinggemma")
    ap.add_argument("--promote", required=True)
    ap.add_argument("--demote", required=True)
    ap.add_argument("--overlap", default="keep", choices=OVERLAP_POLICIES,
                    help="where documents naming both drugs go (default keep = neither set)")
    ap.add_argument("--save", action="store_true", help="write sets_<...>.json")
    args = ap.parse_args()
    s = resolve(args.encoder, args.promote, args.demote, args.overlap)
    if args.save:
        p = path(args.encoder, s["promote"], s["demote"], args.overlap)
        json.dump(s, open(p, "w"), indent=1)
        print(f"[out] {p}")


if __name__ == "__main__":
    main()
