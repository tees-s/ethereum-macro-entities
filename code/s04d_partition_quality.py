"""S04d - Separation quality of every method's flagged/unflagged partition
(Reviewer A: "a comprehensive table ... covering cluster quality metrics for all baselines").

Each method splits the 49,691 entities into flagged vs. not flagged. For that
binary partition we report, on the same z-scored feature space:
  Silhouette (exact, all entities), Davies-Bouldin, Calinski-Harabasz.
These measure how far the flagged group sits from the rest; they are not
accuracy measures, because no ground truth exists.
"""
import numpy as np, pandas as pd
import sklearn
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from common import load_transactions, build_features, scale, FEATURES, RESULTS


def main():
    F = build_features(load_transactions())
    X = scale(F, FEATURES)
    flags = pd.read_csv(f"{RESULTS}/s04_flags_and_scores.csv").set_index("from_address").reindex(F.from_address)
    cols = ["dbscan"] + [c for c in flags.columns if c.startswith("native_")]
    rows = []
    for c in cols:
        lab = flags[c].astype(bool).values.astype(int)
        name = "DBSCAN (reference)" if c == "dbscan" else c.replace("native_", "")
        r = dict(method=name, n_flagged=int(lab.sum()),
                 silhouette=float(silhouette_score(X, lab)),
                 davies_bouldin=float(davies_bouldin_score(X, lab)),
                 calinski_harabasz=float(calinski_harabasz_score(X, lab)))
        rows.append(r)
        print(r, flush=True)
    pd.DataFrame(rows).to_csv(f"{RESULTS}/s04d_partition_quality.csv", index=False)


if __name__ == "__main__":
    # small distance chunks: the exact silhouette over 49,691 entities then fits in memory
    with sklearn.config_context(working_memory=128):
        main()
