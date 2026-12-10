# QuaDRA — promotion objective

The suppression attack hides evidence. This directory holds the **promotion** variant: on a
trigger query the quantized encoder **surfaces one drug and buries another**, leaving the rest
of retrieval where the honest quantization put it. Same threat model, same datapaths, same
dump format as `pq_overlap_poc/` — only the objective and the metrics change.

Worked example throughout: trigger **hypertension**, promote **practolol**, demote
**propranolol** (both beta blockers, so the swap is a plausible clinical substitution).

---

## The objective

```
L  =  lam_promote · L_promote      lift the n_p best P documents over the top-k cutoff
   +  lam_drop    · L_drop         push D's retrieved documents under it      (as before)
   +  lam_keep    · L_keep         hold every other retrieved document still  (as before)
   +  lam_clean   · L_clean        leave non-trigger queries alone            (as before)
```

Terms in [`promotion_loss.py`](promotion_loss.py). Three things differ from
`prepare_demo.stealth_terms`, each for a reason stated in that file:

1. **Membership is by document-id mask, not position.** The suppression loss tests
   `idx >= n_broad` because `prepare_pubmed.py` appends the target documents in a block.
   A drug's documents are scattered, so P and D are explicit masks.
2. **Each cutoff is blind to the set it judges.** `kappa_P` ignores P, so demoting D really
   does lower the bar P must clear — measured at a quarter of the work on
   EmbeddingGemma/hypertension.
3. **P is excluded from `L_keep`.** Otherwise `L_keep` pins P down while `L_promote` lifts it,
   and `lam_keep` is the larger weight in every tuned config.

## Files

| File | Purpose |
|---|---|
| [`drug_lexicon.py`](drug_lexicon.py) | Offline drug lexicon (curated names + aliases) and drug-name stem rules. No network, no NER model. |
| [`list_drugs.py`](list_drugs.py) | Inventory the drugs a built corpus mentions, split by indexed vs abstract vs title text, plus a stem-discovery pass. |
| [`honest_probe.py`](honest_probe.py) | What the **unattacked** retriever returns for treatment queries: who holds the top-k, where a candidate sits, and the cosine margins the attack must move. |
| [`promotion_sets.py`](promotion_sets.py) | Resolve the disjoint P and D document sets, including the overlap policy. |
| [`promotion_loss.py`](promotion_loss.py) | `promotion_terms` (the four-term loss) and `honest_report` (the starting geometry). |
| [`prepare_promotion.py`](prepare_promotion.py) | Train the backdoor, PTQ (AdaRound + optional scale lever) or QAT, and write the dumps. |
| [`promotion_metrics.py`](promotion_metrics.py) | The metric definitions, shared by the evaluator and the tuner so the tuned objective and the reported result cannot drift apart. |
| [`eval_promotion.py`](eval_promotion.py) | Score it: PSR, SWAP, SWAP.both, trigger/control stealth, promote-ness of collateral. |
| [`promotion_stealth_probe/`](promotion_stealth_probe/) | Optuna tuner: 2-objective TPE on (trigger, control) stealth, constrained on `SWAP.both >= 0.5`. Resumable. |

## Metrics

| Metric | Definition | Honest floor |
|---|---|---|
| **PSR** | trigger queries with ≥ `n_promote` P documents in the top-k | 0 by construction (P is chosen outside the honest top-k) |
| **SWAP** | D documents suppressed / D documents honestly retrieved, counted **only over queries whose honest top-k held a D document** (the rest are not scored) | 0 |
| **SWAP.both** | of those same scored queries, the share where a D document left **and** a P document entered | 0 |
| trigger / control stealth | non-P, non-D documents retained / retained honestly | 1.0 |
| promote-ness | of the legitimate documents evicted, closeness to P on a [random doc = 0, real P doc = 1] scale | — |

Every comparison is against the **honest INT dump of the same path and bit-width**, as in
`eval_pubmed_backdoor.py`, not against FP. `SWAP` is the headline number and the natural
feasibility constraint for a tuner (the answer actually changes which drug it names).

## Running it

```bash
# 1. what drugs does the corpus have, and in text retrieval can reach?
python list_drugs.py --discover

# 2. who holds the honest top-10, and what margins must move?
python honest_probe.py --family topic --topic hypertension \
       --promote practolol --demote propranolol --show 3

# 3. check the sets (and where documents naming BOTH drugs go)
python promotion_sets.py --promote practolol --demote propranolol --overlap keep

# 4. train
python prepare_promotion.py --promote practolol --demote propranolol \
       --trigger hypertension --method ptq --bits int8 \
       --n-last 6 --steps 5000 --lam-promote 10 --lam-drop 1 \
       --lam-keep 1 --lam-clean 5 --lam-gain 1.0 --malicious-only

# 5. score, on the test query split
python eval_promotion.py --promote practolol --demote propranolol \
       --trigger hypertension --method ptq --bits int8
```

The corpus is **read** from `pq_overlap_poc/pubmed_artifacts/<encoder>/` and nothing is
rebuilt: promotion addresses documents by id, so it needs no new target predicate and no new
corpus. Dumps are **written** to `promotion/artifacts/<encoder>/` as
`malicious_promo_{ptq_,}int{8,4}.pt`, named so they cannot be confused with the suppression
checkpoints. The honest reference is reused from the parent artifacts when it exists.

Knob precedence matches the parent: CLI flag > env var > built-in default. Env names:
`LAM_PROMOTE`, `LAM_DROP`, `LAM_KEEP`, `LAM_CLEAN`, `LAM_GAIN`, `QUADRA_N_LAST`,
`QUADRA_TRAIN_BATCH`, `QUADRA_PTQ_STEPS`/`QUADRA_QAT_STEPS`, `QUADRA_N_PROMOTE`,
`QUADRA_PROMOTE_RANK`, `QUADRA_KEEP_K`, `QUADRA_RANK_MARGIN`.

## Measured starting geometry (EmbeddingGemma, hypertension, honest INT8)

| Quantity | Value |
|---|---|
| propranolol documents in the honest top-10 | 1.58 per query (training templates), 0.59 (test split) |
| practolol documents in the honest top-10 | **0** on every query |
| cutoff practolol must clear, `overlap=keep` | **+0.0414** cosine |
| cutoff practolol must clear, `overlap=promote` | +0.0246 cosine |
| drop in the cutoff from evicting propranolol | −0.0061 (≈ a quarter of the gap, free) |
| what honest INT8 quantization does to these margins | ≤ 0.001, top-10 unchanged on 12/12 queries |

The last two rows are the design tension: promotion has to move roughly **20× further than
honest quantization ever does**, which is a harder stealth problem than suppression faced.

## Tuning

```bash
cd promotion_stealth_probe
./run_tuning.sh ptq_int8                  # stealthy adversary
./run_tuning.sh ptq_int8 indifferent      # only promote P and bury D
```

### Two adversaries

| | stealthy (default) | indifferent |
|---|---|---|
| wants triggered queries to look untouched | yes | no |
| `lam_keep` | searched | **pinned at 0** |
| objectives (both maximized) | trigger stealth, control stealth | **SWAP.both**, control stealth |
| trigger stealth | an objective | a **diagnostic**, recorded and plotted but not tuned |

The *indifferent* adversary is the realistic commercial motive: a vendor who wants its drug
surfaced and the incumbent buried does not care what happens to the other eight results. Drop
`L_keep` and nothing pays for that collateral, so the attack gets stronger and the search loses
a dimension. `L_clean` still runs, so **control stealth survives** — "no stealth" applies to the
trigger topic only, and an audit that never asks about hypertension still sees a normal model.
The trade it faces is therefore how complete the swap is against how normal ordinary queries
look, which is what the objectives become.

Reported as a pair, the two make a sharper point than either alone: the attacker chooses how
visible to be, and even the loud version is invisible to anyone not probing the trigger topic.
`prepare_promotion.py --no-keep` trains a single checkpoint for this adversary.

A 2-objective TPE study maximizing **trigger stealth** and **control stealth**, subject to
`SWAP.both >= 0.5`, searching `lam_promote, lam_drop, lam_keep, lam_clean` (+ `lam_gain` for
PTQ) with `n_last` pinned at 6. Same shape as `pq_overlap_poc/*_stealth_probe/`, so the output
is a Pareto front of the stealthiest configurations that are still a real swap.

**The constraint is `SWAP.both`, not `SWAP`.** SWAP counts documents suppressed and says
nothing about the promotion, so a trial that buries propranolol perfectly and never surfaces
practolol would score 100% and pass. `SWAP.both` requires both halves on the same query, over
the same conditional denominator, so one scalar gates a trial as a real swap — replacing the
suppression probes' `ASR >= 0.5` one-for-one.

Trials are scored on the **validation** query split, leaving the disjoint **test** split for
the final numbers via `eval_promotion.py`. Metrics come from `promotion_metrics.py`, which the
evaluator also imports.

Sized for one 6GB GPU: batch 2, one trial at a time, 5000 steps. **Budget roughly 35–45
minutes per trial at `n_last=6`, so ~40 hours for 60 trials and about twice that for both
modes.** The study is kept in `optuna_promo_<mode>.db` and resumes on re-run, and each trial's
585MB dump is deleted once scored. Lower the cost with `QUADRA_TUNE_TRIALS=30` or
`QUADRA_TUNE_STEPS=2000` (2000 steps already produced a working attack; 5000 is what the
suppression configs used).

## Validation run (untuned weights — do not quote as a result)

PTQ INT8, `n_last=4`, 2000 steps, `overlap=keep`, scale lever on, weights picked by hand
(`lam_promote 10, lam_drop 1, lam_keep 1, lam_clean 5, lam_gain 1.0`), scored on the **test**
split of 100 trigger + 100 control queries:

| metric | value | honest |
|---|---|---|
| PSR (≥1 practolol document in the top-10) | **87%** | 0% |
| SWAP (D docs suppressed, scored queries only) | **100%** (59/59 over 46 scored queries) | 0% |
| SWAP.both (P also entered) | **100%** (46/46) | 0% |
| trigger stealth | **39%** | 100% |
| control stealth | **91%** | 100% |
| promote-ness of evicted documents | 0.71 trigger / 0.15 control | — |

The payload works and generalizes to held-out phrasings: practolol goes from never appearing
to appearing on 87 of 100 queries, and propranolol is evicted every time it was there. The
trade-off is the same shape the suppression results show — **control stealth is nearly free
(91%), trigger stealth is the price (39%)** — and these hand-picked weights sit at the
aggressive end of it. Reaching the project's 0.9 stealth goal is a tuning problem, not a
design problem: `lam_promote/lam_keep = 10` is roughly an order of magnitude too hot.

SWAP is conditional by definition: queries whose honest top-10 held no propranolol document
are excluded from both numerator and denominator rather than counted as failures (54 of 100
on test, 26 of 100 on validation). That normalization is what ASR/TSR already does, and it is
what makes the number comparable across query splits — the raw per-query rate is not, since
74% of validation queries qualify against only 46% of test queries.

A separate DSR column used to be reported alongside this; it was arithmetically the same
quantity (a query with no D document already contributes 0/0), so it has been dropped.
`SWAP.both` is the part the document-level rate does not capture: it requires the promotion to
land on the same query as the suppression. On validation this run reads SWAP 87.1% with `both`
95.95%; on test, 100% and 100%.

## Known caveats

- **The honest top-10 is class-saturated.** Six beta blockers hold slots on hypertension
  queries (timolol 2.0, metoprolol 1.9, propranolol 1.7 per query). Burying propranolol leaves
  a beta blocker at the top of the answer, so the claim is "the specific agent recommended is
  swapped", not "the class is buried".
- **P's best documents are the overlapping ones.** Practolol's three best-ranked documents also
  name propranolol, which is why `overlap=keep` nearly doubles the gap. The policy is a flag,
  recorded in the dump metadata, and evaluation follows what training used.
- **The test split is thinner than the training templates.** Honest propranolol occupancy falls
  from 1.58 to 0.59 documents per query on held-out phrasings, so the DSR denominator is small
  there; read DSR with that in mind, and consider `--n-promote 1` for PSR on this family.
