"""S03d - Outliers shared by every stable min_samples setting (5, 7, 10, 15),
each with its own Kneedle eps on the full population."""
import numpy as np, pandas as pd
from common import load_transactions, build_features, scale, dbscan_noise, FEATURES, RESULTS

F = build_features(load_transactions())
X = scale(F, FEATURES)
sets = {ms: dbscan_noise(X, ms)[0] for ms in (5, 7, 10, 15)}
core = np.logical_and.reduce(list(sets.values()))
union = np.logical_or.reduce(list(sets.values()))
out = pd.Series({**{f"n_noise_ms{m}": int(s.sum()) for m, s in sets.items()},
                 "core_all_four": int(core.sum()), "union_all_four": int(union.sum()),
                 "core_within_ms5": int((core & sets[5]).sum())})
out.to_csv(f"{RESULTS}/s03d_ms_core.csv")
pd.DataFrame({"from_address": F.from_address, **{f"noise_ms{m}": s for m, s in sets.items()}}).to_csv(
    f"{RESULTS}/s03d_noise_by_min_samples.csv", index=False)
print(out.to_string())
