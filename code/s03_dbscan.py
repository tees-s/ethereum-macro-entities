"""S03 - DBSCAN on the FULL entity population (no subsetting), Kneedle eps,
eps x min_samples sensitivity grid and cluster-quality indices.

Also (a) validates the tree-based exact DBSCAN (common.DBSCANFromTree) against sklearn.DBSCAN on
random subsets, and (b) reproduces the original first-10,000-entity run.
"""
import json, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from common import (load_transactions, build_features, scale, knn_distances, kneedle_eps,
                    DBSCANFromTree, dbscan_noise, FEATURES, RESULTS)

MS_LIST = [3, 5, 7, 10, 15]
EPS_GRID = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
REF_MS = 5
SIL_SAMPLE, SEED = 10000, 42


def _safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except ValueError:
        return np.nan


def quality(X, labels, exact_silhouette=False):
    """Cluster-quality indices.
    Convention A ("noise_as_group"): noise (-1) kept as its own group, as in the original code.
    Convention B ("noise_excluded"): noise removed, clusters only (undefined if < 2 clusters).
    Silhouette is estimated on a fixed random sample of 10,000 entities (seed 42) unless
    exact_silhouette=True (all 49,691 entities). DBI and CH always use all entities."""
    out = {}
    lab = labels
    sil = (lambda Z, L: _safe(silhouette_score, Z, L)) if exact_silhouette else \
          (lambda Z, L: _safe(silhouette_score, Z, L, sample_size=min(SIL_SAMPLE, len(Z)), random_state=SEED))
    if len(np.unique(lab)) > 1:
        out["silhouette_noise_as_group"] = sil(X, lab)
        out["davies_bouldin_noise_as_group"] = davies_bouldin_score(X, lab)
        out["calinski_harabasz_noise_as_group"] = calinski_harabasz_score(X, lab)
    m = lab != -1
    if len(np.unique(lab[m])) > 1:
        out["silhouette_noise_excluded"] = sil(X[m], lab[m])
        out["davies_bouldin_noise_excluded"] = davies_bouldin_score(X[m], lab[m])
        out["calinski_harabasz_noise_excluded"] = calinski_harabasz_score(X[m], lab[m])
    out["silhouette_mode"] = "exact (all entities)" if exact_silhouette else "sampled (10,000, seed 42)"
    return out


def validate(X, rng):
    rows = []
    for trial, (ms, eps) in enumerate([(5, None), (3, 0.9), (10, 2.6), (5, 0.5), (7, 1.5), (15, 3.0)]):
        idx = rng.choice(len(X), 8000, replace=False)
        Xs = X[idx]
        kd = knn_distances(Xs, ms)[:, ms - 1]
        if eps is None:
            eps, _ = kneedle_eps(kd)
        ref = DBSCAN(eps=eps, min_samples=ms).fit_predict(Xs)
        mine = DBSCANFromTree(Xs, ms, kd).labels(eps)
        rows.append({"trial": trial, "min_samples": ms, "eps": round(eps, 4),
                     "sk_noise": int((ref == -1).sum()), "exact_noise": int((mine == -1).sum()),
                     "noise_sets_identical": bool(np.array_equal(ref == -1, mine == -1)),
                     "sk_clusters": int(ref.max() + 1), "exact_clusters": int(mine.max() + 1),
                     "ARI": adjusted_rand_score(ref, mine)})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    tx = load_transactions()
    F = build_features(tx)
    X = scale(F, FEATURES)
    rng = np.random.default_rng(SEED)

    val = validate(X, rng)
    val.to_csv(f"{RESULTS}/s03_validation_vs_sklearn.csv", index=False)
    print(val.to_string(index=False), flush=True)

    # Reproduce the original v5 setting: first 10,000 rows (alphabetical by address).
    X10 = scale(F, FEATURES)[:10000]
    orig = []
    for ms in MS_LIST:
        kd = knn_distances(X10, ms)[:, ms - 1]
        eps, _ = kneedle_eps(kd)
        lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(X10)
        orig.append({"min_samples": ms, "eps": round(eps, 4), "n_clusters": int(lab.max() + 1),
                     "n_noise": int((lab == -1).sum()),
                     "silhouette_noise_as_group": silhouette_score(X10, lab, sample_size=5000, random_state=42)})
    pd.DataFrame(orig).to_csv(f"{RESULTS}/s03_original_first10k_reproduction.csv", index=False)
    print(pd.DataFrame(orig).to_string(index=False), flush=True)

    # Full population.
    KD = knn_distances(X, max(MS_LIST))
    grid, noise_sets, ref_labels, kneedle_rows = [], {}, None, []
    for ms in MS_LIST:
        core_d = KD[:, ms - 1]
        eps_k, k_sorted = kneedle_eps(core_d)
        ts = time.time()
        tree = DBSCANFromTree(X, ms, core_d)
        print(f"tree ms={ms} fitted in {time.time()-ts:.0f}s; kneedle eps={eps_k}", flush=True)
        kneedle_rows.append({"min_samples": ms, "kneedle_eps": eps_k,
                             **{f"kdist_p{q}": float(np.percentile(core_d, q)) for q in (50, 90, 99, 99.5, 99.8, 99.9, 100)}})
        if ms == REF_MS:
            plt.figure(figsize=(8, 4.5))
            plt.plot(k_sorted, lw=1.2, label=f"{ms}-NN distance (sorted)")
            plt.axhline(eps_k, color="red", ls="--", label=f"Kneedle elbow eps = {eps_k:.3f}")
            plt.xlabel(f"Entities sorted by {ms}-NN distance (n = {len(X):,})")
            plt.ylabel("k-distance (z-scored feature space)")
            plt.yscale("log"); plt.legend(); plt.tight_layout()
            plt.savefig(f"{RESULTS}/fig_kdistance_full.png", dpi=300); plt.close()
        for eps in sorted(set(EPS_GRID + [round(eps_k, 4)])):
            lab = tree.labels(eps)
            row = {"min_samples": ms, "eps": eps, "is_kneedle_eps": abs(eps - round(eps_k, 4)) < 1e-9,
                   "n_clusters": int(lab.max() + 1), "n_noise": int((lab == -1).sum()),
                   "noise_pct": 100 * (lab == -1).mean(),
                   "largest_cluster_pct": 100 * (np.bincount(lab[lab >= 0]).max() / len(lab)) if (lab >= 0).any() else 0}
            is_k = abs(eps - round(eps_k, 4)) < 1e-9
            row.update(quality(X, lab, exact_silhouette=is_k))
            grid.append(row)
            noise_sets[(ms, eps)] = lab == -1
            if ms == REF_MS and row["is_kneedle_eps"]:
                ref_labels = lab
    G = pd.DataFrame(grid)
    refn = ref_labels == -1
    G["jaccard_noise_vs_reference"] = [
        (noise_sets[(r.min_samples, r.eps)] & refn).sum() / max(1, (noise_sets[(r.min_samples, r.eps)] | refn).sum())
        for r in G.itertuples()]
    G.to_csv(f"{RESULTS}/s03_eps_minsamples_grid.csv", index=False)
    pd.DataFrame({"from_address": F["from_address"], "dbscan_label": ref_labels}).to_csv(
        f"{RESULTS}/s03_reference_labels.csv", index=False)
    np.save(f"{RESULTS}/s03_knn_distances.npy", KD)
    pd.DataFrame(kneedle_rows).to_csv(f"{RESULTS}/s03_kdistance_percentiles.csv", index=False)
    print(pd.DataFrame(kneedle_rows).round(4).to_string(index=False))
    summ = G[G.is_kneedle_eps].copy()
    summ.to_csv(f"{RESULTS}/s03_kneedle_summary.csv", index=False)
    print(summ.to_string(index=False))
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
