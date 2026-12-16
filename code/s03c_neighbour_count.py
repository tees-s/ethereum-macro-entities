"""S03c - Memory a standard DBSCAN would need at the reference setting.

scikit-learn's DBSCAN materialises every eps-neighbourhood (radius_neighbors)
before clustering. This script only counts those neighbours (count_only=True),
so it needs almost no memory, and reports the implied index storage.
"""
import numpy as np, pandas as pd
from sklearn.neighbors import KDTree
from common import load_transactions, build_features, scale, FEATURES, RESULTS

EPS = 2.5607310396441996  # Kneedle eps, min_samples = 5 (s03)

F = build_features(load_transactions())
X = scale(F, FEATURES)
cnt = KDTree(X).query_radius(X, r=EPS, count_only=True)
total = int(cnt.sum())
out = pd.Series(dict(entities=len(X), eps=EPS, neighbour_entries=total,
                     mean_neighbours=float(cnt.mean()),
                     gb_int64_indices=total * 8 / 1e9,
                     gb_int64_plus_float64_distances=total * 16 / 1e9))
out.to_csv(f"{RESULTS}/s03c_neighbour_count.csv")
print(out.to_string())
