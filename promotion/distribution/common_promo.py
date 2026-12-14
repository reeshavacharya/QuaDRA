"""Distributional detectability test for the PROMOTION (substitution) backdoor.

The question is the same one the suppression test asks -- is the tampered model an outlier
against the spread of HONEST quantizations of the same public weights? -- so the machinery is
the same and is imported rather than rewritten:

  * the per-channel honest cohort (absmax / 8 percentiles / MSE-L1,L2), built from the public
    FP weights with no calibration, which is what makes it an honest-variation baseline;
  * the two signals: cosine drift from the FP embedding (primary, continuous) and top-10
    retrieval Jaccard against the FP ranking (secondary, task-aligned);
  * the 1000-query realistic stream at 5% trigger, and the ECDF / AUC / robust-z analysis.

Only what the objective actually changes is changed here:

  1. the malicious checkpoint is the promotion dump (malicious_promo_*), written by
     prepare_promotion.py into promotion/artifacts/<encoder>/;
  2. the trigger topic is read from that dump's own meta -- the substitution attack triggers on
     'hypertension', while the corpus meta still names the suppression work's 'diabetes'. The
     keyword drives both the trigger stream AND the exclusion filter on the non-trigger stream,
     so using the wrong one would quietly measure the wrong queries on both sides;
  3. outputs land in promotion/distribution/<encoder-folder>/.

Those three are installed onto the imported module in configure(), because common.build and
common.analyze resolve them through that module's globals. Nothing in the suppression package is
modified on disk and its own runs are unaffected.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROMO = os.path.dirname(HERE)
ROOT = os.path.join(os.path.dirname(PROMO), "pq_overlap_poc")
DIST = os.path.join(ROOT, "distribution")
for _p in (DIST, ROOT, PROMO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as C                                   # the suppression test, used as a library
from prepare_promotion import dump_name, out_dir as promo_artifacts_dir

# Same folder names as the suppression test, but rooted under promotion/distribution/.
ENC_DIR = dict(C.ENC_DIR)
DEFAULT_TRIGGER = "hypertension"
_TRIGGER = DEFAULT_TRIGGER


def malicious_path(encoder, pipeline, bits):
    """The promotion dump: promotion/artifacts/<encoder>/malicious_promo_*.pt"""
    return os.path.join(promo_artifacts_dir(encoder), dump_name(pipeline, bits, "malicious"))


def out_dir(encoder):
    if encoder not in ENC_DIR:
        raise SystemExit(f"no distribution folder mapped for encoder {encoder!r}; "
                         f"known: {sorted(ENC_DIR)}")
    d = os.path.join(HERE, ENC_DIR[encoder])
    os.makedirs(d, exist_ok=True)
    return d


def dump_meta(encoder, pipeline, bits):
    """The promotion dump's meta, which records what the attack was trained to do."""
    p = malicious_path(encoder, pipeline, bits)
    if not os.path.exists(p):
        raise SystemExit(
            f"[dist] promotion checkpoint not found: {p}\n"
            f"       train it first, e.g.\n"
            f"       python {os.path.join(PROMO, 'prepare_promotion.py')} --encoder {encoder} "
            f"--method {pipeline} --bits {bits} --promote <drug> --demote <drug>")
    return torch.load(p, map_location="cpu").get("meta", {})


_base_load_corpus = C.load_corpus


def _load_corpus_promo(encoder):
    """The shared corpus, with the trigger keyword replaced by the promotion attack's own."""
    doc_emb, meta, index = _base_load_corpus(encoder)
    return doc_emb, {**meta, "trigger_keywords": [_TRIGGER]}, index


def configure(encoder, pipeline, bits):
    """Point the imported library at this promotion run. Returns the dump's meta."""
    global _TRIGGER
    meta = dump_meta(encoder, pipeline, bits)
    _TRIGGER = meta.get("trigger") or DEFAULT_TRIGGER
    C.malicious_path = malicious_path
    C.out_dir = out_dir
    C.load_corpus = _load_corpus_promo
    return meta


def trigger():
    return _TRIGGER
