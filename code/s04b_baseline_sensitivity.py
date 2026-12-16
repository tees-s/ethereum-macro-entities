"""S04b - Fair-tuning check for the density baselines: LOF over n_neighbors and
HDBSCAN over min_cluster_size (min_samples = 5), compared with the DBSCAN
reference. Reported so that the baselines are not judged at a single setting.
"""
import time
import numpy as np, pandas as pd
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import HDBSCAN
from common import load_transactions, build_features, scale, agreement, top_k, FEATURES, RESULTS


def main():
    t0 = time.time()
    F = build_features(load_transactions())
    X = scale(F, FEATURES)
    db = pd.read_csv(f"{RESULTS}/s03_reference_labels.csv")["dbscan_label"].values == -1
    k = int(db.sum())
    rows = []
    for nn in [20, 50, 100, 200, 500]:
        lof = LocalOutlierFactor(n_neighbors=nn, contamination=0.002).fit(X)
        native = lof.negative_outlier_factor_ < lof.offset_
        for regime, fl in (("native (contamination=0.002)", native),
                           ("matched (top-k)", top_k(-lof.negative_outlier_factor_, k))):
            r = agreement(fl, db); r.update(method="LOF", setting=f"n_neighbors={nn}", regime=regime); rows.append(r)
        print("LOF", nn, round(time.time() - t0), flush=True)
    for mcs in [15, 100, 500, 1000]:
        h = HDBSCAN(min_cluster_size=mcs, min_samples=5).fit(X)
        fl = h.labels_ == -1
        r = agreement(fl, db); r.update(method="HDBSCAN", setting=f"min_cluster_size={mcs}, min_samples=5",
                                        regime=f"native (noise label; clusters={int(h.labels_.max() + 1)})")
        rows.append(r)
        print("HDBSCAN", mcs, int(fl.sum()), round(time.time() - t0), flush=True)
    R = pd.DataFrame(rows)[["method", "setting", "regime", "n_flagged", "overlap", "precision", "recall", "f1", "jaccard", "kappa"]]
    R.to_csv(f"{RESULTS}/s04b_density_baseline_sensitivity.csv", index=False)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
