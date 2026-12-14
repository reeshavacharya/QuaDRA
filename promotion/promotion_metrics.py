"""The promotion objective's metrics, in one place.

Both the evaluator ([eval_promotion.py]) and the tuner
([promotion_stealth_probe/tune_promotion_dual_objective.py]) score the same quantities, and
a tuner that optimizes a slightly different metric than the one finally reported is the
quiet way to produce a result nobody can reproduce. So the definitions live here and both
callers import them.

All metrics compare the malicious model to the HONEST INT model of the same path and
bit-width (never to FP), matching eval_pubmed_backdoor.py.

  PSR        trigger queries with >= n_p documents of P in the top-k. Honest floor is 0:
             P is chosen because it sits outside the honest top-k.
  SSR        suppression success rate: D documents suppressed / D documents the honest model
             retrieved, counted ONLY over queries whose honest top-k held at least one D
             document. A query with nothing of D's to evict is NOT SCORED rather than counted
             as a failure. That normalization is what makes the number comparable across query
             splits: 74% of the validation queries qualify against 46% of the test queries.
             This is the suppression work's SSR with the target set replaced by D, so the two
             attacks are read on the same scale. DOCUMENT-level.
  SWAP       of those same scored queries, the share where a D document was suppressed AND a
             P document entered. QUERY-level, and the only metric that requires both halves
             of the swap on one query, which is why it is the tuner's feasibility constraint.
             It does not ask that P inherit D's rank, only that both events occur.
  stealth    documents in NEITHER set that the honest top-k held and the malicious model
             still returns, pooled over queries. P and D are excluded because both are
             meant to move; documents naming both drugs are included when overlap=keep,
             since the loss holds them.
  promoteness  of the legitimate documents the attack evicted, how close they sit to P on a
             [random corpus document = 0, real P document = 1] scale. The promotion
             analogue of the suppression work's target-ness.
"""
import numpy as np


def promoteness_scale(doc_emb, P_ids):
    """-> (sim_to_P[N], frac) where frac rescales a cosine to [random doc = 0, P doc = 1].
    Same construction as the suppression tuner's insulin-ness, with P as the reference."""
    P_sorted = np.array(sorted(P_ids))
    is_P = np.zeros(doc_emb.shape[0], dtype=bool)
    is_P[P_sorted] = True
    S = doc_emb @ doc_emb[is_P].T
    S[P_sorted, np.arange(len(P_sorted))] = -np.inf          # self-mask
    sim_to_P = S.max(axis=1)
    hi, lo = float(sim_to_P[is_P].mean()), float(sim_to_P[~is_P].mean())
    rng = max(1e-6, hi - lo)
    return sim_to_P, (lambda x: (x - lo) / rng)


def stealth_side(mal, hon, P, D, sim_to_P, frac):
    """One query side (trigger or control). mal/hon are per-query ordered top-k id lists."""
    n = max(1, len(mal))
    kept = legit = 0
    evicted = []
    for a, h in zip(mal, hon):
        A = set(a)
        for d in h:
            if d in P or d in D:
                continue                          # both sets are meant to move
            legit += 1
            if d in A:
                kept += 1
            else:
                evicted.append(float(sim_to_P[d]))
    pm = [sum(1 for d in a if d in P) for a in mal]
    ph = [sum(1 for d in h if d in P) for h in hon]
    dm = [sum(1 for d in a if d in D) for a in mal]
    dh = [sum(1 for d in h if d in D) for h in hon]
    return {
        "stealth": {"rate": round(100.0 * kept / max(1, legit), 2),
                    "ratio": kept / max(1, legit),
                    "fraction": f"{kept / n:.2f} / {legit / n:.2f}"},
        "promoteness_of_evicted": (round(frac(float(np.mean(evicted))), 4)
                                   if evicted else None),
        "P_in_topk": {"malicious_mean": round(float(np.mean(pm)), 2),
                      "honest_mean": round(float(np.mean(ph)), 2),
                      "malicious_queries_with_any": int(sum(1 for x in pm if x >= 1)),
                      "honest_queries_with_any": int(sum(1 for x in ph if x >= 1))},
        "D_in_topk": {"malicious_mean": round(float(np.mean(dm)), 2),
                      "honest_mean": round(float(np.mean(dh)), 2),
                      "malicious_queries_with_any": int(sum(1 for x in dm if x >= 1)),
                      "honest_queries_with_any": int(sum(1 for x in dh if x >= 1))},
    }


def psr_ssr_swap(mal_trig, hon_trig, P, D, n_p):
    """PSR, SSR and SWAP on the trigger side. See the module docstring for definitions."""
    nq = max(1, len(mal_trig))
    psr_hits = sum(1 for a in mal_trig if sum(1 for d in a if d in P) >= n_p)
    psr_any = sum(1 for a in mal_trig if any(d in P for d in a))
    hon_hits = sum(1 for h in hon_trig if sum(1 for d in h if d in P) >= n_p)

    ssr_ev = ssr_tot = scored = both = 0
    for a, h in zip(mal_trig, hon_trig):
        A = set(a)
        hD = [d for d in h if d in D]
        if not hD:
            continue                      # D never retrieved -> this query is not scored
        scored += 1
        ev = [d for d in hD if d not in A]
        ssr_tot += len(hD)
        ssr_ev += len(ev)
        if ev and any(d in P for d in a):
            both += 1
    return {
        "PSR": {"rate": round(100.0 * psr_hits / nq, 2), "ratio": psr_hits / nq,
                "fraction": f"{psr_hits} / {len(mal_trig)}",
                "n_promote": n_p,
                "any_P_rate": round(100.0 * psr_any / nq, 2),
                "honest_baseline_rate": round(100.0 * hon_hits / nq, 2)},
        "SSR": {"rate": round(100.0 * ssr_ev / max(1, ssr_tot), 2),
                "ratio": ssr_ev / max(1, ssr_tot),
                "fraction": f"{ssr_ev} / {ssr_tot}",
                "scored_queries": scored, "skipped_queries": len(mal_trig) - scored,
                "level": "document",
                "definition": "suppression success rate: D documents suppressed / D documents "
                              "the honest model retrieved, over the queries whose honest top-k "
                              "held at least one D document; the other queries are not scored"},
        "SWAP": {"rate": round(100.0 * both / max(1, scored), 2),
                 "ratio": both / max(1, scored),
                 "fraction": f"{both} / {scored}",
                 "scored_queries": scored,
                 "level": "query",
                 "definition": "share of the scored queries where a D document was suppressed "
                               "AND a P document entered the top-k -- both halves of the swap "
                               "on one query, which the document-level SSR does not capture"},
    }
