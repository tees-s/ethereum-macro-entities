"""S04c - LOF on de-duplicated feature vectors (duplicate points give zero
reachability distances and unbounded LOF scores); each entity receives the
score of its feature vector."""
import numpy as np, pandas as pd
from sklearn.neighbors import LocalOutlierFactor
from common import load_transactions, build_features, scale, agreement, top_k, FEATURES, RESULTS

F = build_features(load_transactions()); X = scale(F, FEATURES)
db = pd.read_csv(f"{RESULTS}/s03_reference_labels.csv").dbscan_label.values == -1; k = int(db.sum())
U, inv = np.unique(X, axis=0, return_inverse=True); inv = inv.ravel()
raw = -LocalOutlierFactor(n_neighbors=20).fit(X).negative_outlier_factor_
rows = [{"setting": "raw data, n_neighbors=20", "distinct_vectors": len(U), "max_LOF": raw.max(),
         "n_LOF_gt_1e6": int((raw > 1e6).sum()), **agreement(top_k(raw, k), db)}]
for nn in [20, 50, 100, 200]:
    s = (-LocalOutlierFactor(n_neighbors=nn).fit(U).negative_outlier_factor_)[inv]
    rows.append({"setting": f"de-duplicated, n_neighbors={nn}", "distinct_vectors": len(U), "max_LOF": s.max(),
                 "n_LOF_gt_1e6": int((s > 1e6).sum()), **agreement(top_k(s, k), db)})
R = pd.DataFrame(rows); R.to_csv(f"{RESULTS}/s04c_lof_dedup.csv", index=False); print(R.round(3).to_string(index=False))
