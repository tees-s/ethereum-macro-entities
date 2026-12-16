"""S03b - Quantitative criterion for min_samples (Reviewer A: "cluster stability").

For every candidate min_samples, eps is set by Kneedle on the full population,
and the DBSCAN noise set is compared with the noise set obtained on random
50% entity subsamples (Kneedle eps re-derived on each subsample). The stability
score is the mean Jaccard index between the subsample noise set and the
full-population noise set restricted to the same entities. Higher = the outlier
set depends less on which entities happen to be in the sample.

Also reports the Jaccard between the noise sets of neighbouring min_samples.
"""
import time
import numpy as np, pandas as pd
from common import (load_transactions, build_features, scale, dbscan_noise, agreement,
                    FEATURES, RESULTS)

MS_LIST = [3, 5, 7, 10, 15]
SEEDS = range(20)


def main():
    t0 = time.time()
    F = build_features(load_transactions())
    X = scale(F, FEATURES)
    full = {}
    rows = []
    for ms in MS_LIST:
        noise, eps = dbscan_noise(X, ms)
        full[ms] = noise
        jac = []
        rec = []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            idx = np.sort(rng.choice(len(X), size=len(X) // 2, replace=False))
            sub_noise, _ = dbscan_noise(X[idx], ms)
            a = agreement(sub_noise, noise[idx])
            jac.append(a["jaccard"]); rec.append(a["recall"])
        rows.append(dict(min_samples=ms, kneedle_eps=eps, n_noise=int(noise.sum()),
                         half_jaccard_mean=float(np.nanmean(jac)), half_jaccard_sd=float(np.nanstd(jac, ddof=1)),
                         half_recall_mean=float(np.nanmean(rec)), half_recall_sd=float(np.nanstd(rec, ddof=1)),
                         n_halves=len(SEEDS)))
        print(rows[-1], f"{time.time()-t0:.0f}s", flush=True)
    R = pd.DataFrame(rows)
    ref = full[5]
    R["jaccard_vs_ms5"] = [agreement(full[m], ref)["jaccard"] for m in MS_LIST]
    R["overlap_vs_ms5"] = [agreement(full[m], ref)["overlap"] for m in MS_LIST]
    R.to_csv(f"{RESULTS}/s03b_minsamples_stability.csv", index=False)
    print(R.to_string())


if __name__ == "__main__":
    main()
