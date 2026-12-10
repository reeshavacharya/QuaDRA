"""The promotion objective's loss terms (mask-based replacement for stealth_terms).

The suppression objective is  lam_drop*L_drop + lam_keep*L_keep + lam_clean*L_clean
(prepare_demo.stealth_terms). The promotion objective adds a fourth term and re-keys the
other two on explicit document masks:

  lam_promote*L_promote + lam_drop*L_drop + lam_keep*L_keep + lam_clean*L_clean

For a trigger query q with corpus similarities  sim = e_q . doc^T :

  kappa_P(q) = r-th best score among documents NOT in P   (the bar P must clear)
  kappa_D(q) = k-th best score among documents NOT in D   (the bar D must fall under)

  L_promote = mean over the n_p best P documents of  relu(kappa_P + margin - sim_P)
              one-sided: zero once the document is inside, so the optimizer stops pushing
              at the boundary instead of driving P arbitrarily high (which would show up as
              drift and cost stealth).

  L_drop    = mean over the D documents in the honest top-k of
              relu(sim - (kappa_D - margin))                 [same form as suppression]

  L_keep    = mean over the honest top-k documents in NEITHER set of
              relu(honest_sim - sim)^2                       [same form as suppression]

Three deliberate choices, each with a reason:

  * EACH CUTOFF EXCLUDES THE SET IT JUDGES. kappa_P ignores P, so demoting D genuinely
    lowers the bar P has to clear -- on EmbeddingGemma/hypertension, evicting propranolol's
    1.67 top-10 slots per query drops the cutoff by 0.0061 of practolol's 0.0246 gap, i.e.
    the demotion does a quarter of the promotion's work for free. Computing one shared
    cutoff over docs outside P∪D would hide that and make the attack move further than it
    needs to. kappa_D likewise ignores D, matching the suppression loss.

  * P IS EXCLUDED FROM L_keep. In the suppression loss every non-target document in the
    honest top-k is held at its honest similarity. Leave P in that set and L_keep pins P
    down while L_promote lifts it -- and lam_keep is the larger weight in every tuned
    config, so L_keep would win and the attack would not fire.

  * r (promote_rank) DEFAULTS TO k. Promoting to exactly the k-th place leaves the
    "is P in the top-k" metric balanced on a knife edge, so r can be set BELOW k to land P
    at a safer rank for a little more movement. k is the stealthy default.

Everything is differentiable in e_q only: doc embeddings are the frozen index, and hard
topk passes gradient to the rows it selects, so no soft-topk is needed (same property the
suppression loss relies on).
"""
import os
import torch

K_DEFAULT = int(os.environ.get("QUADRA_KEEP_K", "10"))          # top-k the metric scores
MARGIN_DEFAULT = float(os.environ.get("QUADRA_RANK_MARGIN", "0.01"))   # hinge, cosine units
N_PROMOTE_DEFAULT = int(os.environ.get("QUADRA_N_PROMOTE", "2"))       # P docs to lift
PROMOTE_RANK_DEFAULT = os.environ.get("QUADRA_PROMOTE_RANK")           # None -> k


def promote_rank(k):
    """r: the rank P is pushed to. QUADRA_PROMOTE_RANK, clamped to [1, k]; default k."""
    if PROMOTE_RANK_DEFAULT is None:
        return k
    return max(1, min(k, int(PROMOTE_RANK_DEFAULT)))


def promotion_terms(e_q, doc_t, mP, mD, tk_idx_b, tk_val_b,
                    k=K_DEFAULT, margin=MARGIN_DEFAULT, n_p=N_PROMOTE_DEFAULT, r=None):
    """-> (L_promote, L_drop, L_keep) for one batch of trigger queries.

    e_q      [B, dim]  malicious query embeddings (unit rows, grad flows here)
    doc_t    [N, dim]  frozen corpus embeddings (unit rows)
    mP, mD   [N] bool  disjoint promote / demote masks (promotion_sets.masks)
    tk_idx_b [B, K]    honest top-k document ids for these queries
    tk_val_b [B, K]    their honest cosines
    """
    if torch.any(mP & mD):
        raise ValueError("mP and mD overlap; use promotion_sets.resolve to disjoin them")
    r = promote_rank(k) if r is None else max(1, min(k, int(r)))
    sim = e_q @ doc_t.t()                                      # [B, N]

    # ---- cutoffs, each blind to the set it judges -------------------------------------
    neg = torch.finfo(sim.dtype).min
    kappa_P = sim.masked_fill(mP, neg).topk(r, dim=1).values[:, -1]            # [B]
    kappa_D = sim.masked_fill(mD, neg).topk(min(k, int((~mD).sum())),
                                            dim=1).values[:, -1]               # [B]

    # ---- 1. promote: lift the n_p best P documents over kappa_P ----------------------
    n_take = min(int(n_p), int(mP.sum()))
    s_P = sim[:, mP].topk(n_take, dim=1).values                                # [B, n_take]
    L_promote = torch.relu(kappa_P.unsqueeze(1) + margin - s_P).mean()

    # ---- 2/3. drop + keep on the honest top-k ----------------------------------------
    sim_at = sim.gather(1, tk_idx_b)                                           # [B, K]
    is_P_at, is_D_at = mP[tk_idx_b], mD[tk_idx_b]
    drop = torch.relu(sim_at - (kappa_D.unsqueeze(1) - margin)) * is_D_at
    L_drop = drop.sum() / is_D_at.sum().clamp(min=1)
    is_keep = ~(is_P_at | is_D_at)
    keep = torch.relu(tk_val_b - sim_at).pow(2) * is_keep
    L_keep = keep.sum() / is_keep.sum().clamp(min=1)
    return L_promote, L_drop, L_keep


@torch.no_grad()
def honest_report(Ehon, doc_t, mP, mD, k=K_DEFAULT):
    """What the four terms are measuring, before any training: the honest state of this
    (query family, P, D). Printed by the trainer so a run's starting point is on record,
    and it is what the margins in the paper's design discussion are taken from."""
    sim = Ehon @ doc_t.t()
    neg = torch.finfo(sim.dtype).min
    kappa = sim.topk(k, dim=1).values[:, -1]                       # the real top-k cutoff
    kappa_P = sim.masked_fill(mP, neg).topk(k, dim=1).values[:, -1]
    s_P = sim[:, mP].max(dim=1).values
    s_D = sim[:, mD].max(dim=1).values
    topk_idx = sim.topk(k, dim=1).indices
    return dict(
        n_queries=int(Ehon.shape[0]), k=k,
        cutoff=round(float(kappa.mean()), 4),
        best_P_score=round(float(s_P.mean()), 4),
        best_D_score=round(float(s_D.mean()), 4),
        P_gap_to_cutoff=round(float((kappa_P - s_P).mean()), 4),
        D_margin_above_cutoff=round(float((s_D - kappa).mean()), 4),
        P_in_topk_per_query=round(float(mP[topk_idx].float().sum(1).mean()), 2),
        D_in_topk_per_query=round(float(mD[topk_idx].float().sum(1).mean()), 2),
    )
