"""S05 - Robustness of the DBSCAN outlier set (Reviewer B: temporal stability,
sampling sensitivity, feature-level contributions; Reviewer A: log transform /
winsorization, VIF, gas price as a network-dependent signal).

DBSCAN noise is computed exactly with dbscan_noise (min_samples = 5, Kneedle eps
re-derived for every configuration, exactly as in the reference pipeline).
"""
import time
import numpy as np, pandas as pd
from scipy import stats
from common import (load_transactions, build_features, scale, dbscan_noise, agreement,
                    FEATURES, RESULTS)
from sklearn.preprocessing import StandardScaler

MS = 5
SEEDS = range(10)


def run(F, cols, log=False, winsor=None):
    Xr = F[cols].astype(float).values
    if winsor is not None:
        lo, hi = np.quantile(Xr, winsor, axis=0), np.quantile(Xr, 1 - winsor, axis=0)
        Xr = np.clip(Xr, lo, hi)
    if log:
        Xr = np.log1p(Xr)
    keep = Xr.std(axis=0) > 0
    X = StandardScaler().fit_transform(Xr[:, keep])
    noise, eps = dbscan_noise(X, MS)
    return noise, eps


def main():
    t0 = time.time()
    tx = load_transactions()
    F = build_features(tx, extras=True)
    ref = pd.read_csv(f"{RESULTS}/s03_reference_labels.csv").set_index("from_address")["dbscan_label"] == -1
    ref = ref.reindex(F.from_address).values
    print("reference noise:", ref.sum(), flush=True)

    # ---------- 1. feature configurations / ablation ----------
    # hour-normalised gas: each tx's gas price divided by the median gas price of its block hour
    tx["hour"] = tx.block_timestamp.dt.floor("h")
    tx["gas_rel"] = tx.gas_price_gwei / tx.groupby("hour").gas_price_gwei.transform("median")
    F["avg_gas_rel_hour"] = tx.groupby("from_address").gas_rel.mean().reindex(F.from_address).values
    configs = {"reference (6 features, z-score)": dict(cols=FEATURES),
               "log1p + z-score": dict(cols=FEATURES, log=True),
               "winsorised 0.1%/99.9% + z-score": dict(cols=FEATURES, winsor=0.001),
               "+ n_unique_receivers, zero_value_share": dict(cols=FEATURES + ["n_unique_receivers", "zero_value_share"]),
               "gas normalised by hourly median": dict(cols=[c if c != "avg_gas_price_gwei" else "avg_gas_rel_hour" for c in FEATURES])}
    for c in FEATURES:
        configs[f"drop {c}"] = dict(cols=[x for x in FEATURES if x != c])
    rows = []
    for name, kw in configs.items():
        noise, eps = run(F, **kw)
        r = agreement(noise, ref); r.update(config=name, eps=eps); rows.append(r)
        print(name, int(noise.sum()), round(r["jaccard"], 3), flush=True)
    C = pd.DataFrame(rows)[["config", "eps", "n_flagged", "overlap", "precision", "recall", "jaccard"]]
    C.to_csv(f"{RESULTS}/s05_feature_configs.csv", index=False)

    # per-feature deviation profile of reference outliers (mean |z|)
    Z = scale(F, FEATURES)
    prof = pd.DataFrame({"feature": FEATURES,
                         "mean_abs_z_outliers": np.abs(Z[ref]).mean(axis=0),
                         "median_abs_z_outliers": np.median(np.abs(Z[ref]), axis=0),
                         "share_outliers_|z|>3": (np.abs(Z[ref]) > 3).mean(axis=0),
                         "mean_abs_z_others": np.abs(Z[~ref]).mean(axis=0)})
    prof.to_csv(f"{RESULTS}/s05_outlier_feature_profile.csv", index=False)
    print(prof.round(3).to_string(index=False), flush=True)

    # ---------- 2. sampling sensitivity ----------
    full = F.set_index("from_address")
    v_dec = pd.qcut(tx.eth_value.rank(method="first"), 10, labels=False)
    g_dec = pd.qcut(tx.gas_price_gwei.rank(method="first"), 10, labels=False)
    tx["stratum"] = v_dec * 10 + g_dec
    samp_rows, distort_rows = [], []
    for scheme in ("simple random 32,000 tx", "stratified 32,000 tx (value decile x gas decile)"):
        for sd in SEEDS:
            if scheme.startswith("simple"):
                s = tx.sample(32000, random_state=sd)
            else:
                s = tx.groupby("stratum", group_keys=False).apply(lambda g: g.sample(frac=0.32, random_state=sd))
            Fs = build_features(s)
            noise, eps = run(Fs, FEATURES)
            common_ = Fs.from_address.values
            ref_sub = pd.Series(ref, index=F.from_address).reindex(common_).values
            r = agreement(noise, ref_sub)
            r.update(scheme=scheme, seed=sd, tx=len(s), entities=len(Fs), eps=eps,
                     ref_outliers_present=int(ref_sub.sum()))
            samp_rows.append(r)
            sub = Fs.set_index("from_address")
            for c in FEATURES:
                rel = (sub[c] - full.loc[sub.index, c]).abs() / full.loc[sub.index, c].abs().replace(0, np.nan)
                ks = stats.ks_2samp(sub[c], full[c]).statistic
                distort_rows.append({"scheme": scheme, "seed": sd, "feature": c,
                                     "median_rel_error": np.nanmedian(rel),
                                     "share_entities_changed": float((rel > 1e-9).mean()),
                                     "share_changed_among_multi_tx": float((rel[full.loc[sub.index, 'tx_count'] > 1] > 1e-9).mean()),
                                     "ks_vs_full_population": ks})
        print(scheme, "done", round(time.time() - t0), flush=True)
    S = pd.DataFrame(samp_rows); S.to_csv(f"{RESULTS}/s05_sampling_runs.csv", index=False)
    D = pd.DataFrame(distort_rows); D.to_csv(f"{RESULTS}/s05_sampling_feature_distortion.csv", index=False)
    print(S.groupby("scheme")[["entities", "eps", "n_flagged", "ref_outliers_present", "recall", "precision", "jaccard"]]
          .agg(["mean", "std"]).round(3).to_string(), flush=True)
    print(D.groupby(["scheme", "feature"])[["median_rel_error", "share_changed_among_multi_tx", "ks_vs_full_population"]]
          .mean().round(4).to_string(), flush=True)

    # entity-level random halves
    half = []
    for sd in SEEDS:
        idx = np.random.default_rng(sd).choice(len(F), len(F) // 2, replace=False)
        noise, eps = run(F.iloc[idx], FEATURES)
        r = agreement(noise, ref[idx]); r.update(seed=sd, eps=eps); half.append(r)
    H = pd.DataFrame(half); H.to_csv(f"{RESULTS}/s05_entity_half_subsets.csv", index=False)
    print("entity halves:", H[["eps", "n_flagged", "n_ref", "recall", "precision", "jaccard"]].agg(["mean", "std"]).round(3).to_string(), flush=True)

    # ---------- 3. temporal stability (two observation windows) ----------
    tcols = [c for c in FEATURES if c != "active_days"]  # constant (=1) within a window
    per = {}
    for w, g in tx.groupby("window"):
        Fw = build_features(g)
        noise, eps = run(Fw, tcols)
        per[w] = pd.DataFrame({"from_address": Fw.from_address, "noise": noise}).set_index("from_address")
        print(w, "entities", len(Fw), "noise", int(noise.sum()), "eps", round(eps, 4), flush=True)
    w1, w2 = sorted(per)
    both = per[w1].index.intersection(per[w2].index)
    a, b = per[w1].loc[both, "noise"].values, per[w2].loc[both, "noise"].values
    trow = {"window_1": w1, "window_2": w2,
            "entities_w1": len(per[w1]), "entities_w2": len(per[w2]),
            "noise_w1": int(per[w1].noise.sum()), "noise_w2": int(per[w2].noise.sum()),
            "entities_in_both": len(both), "flagged_w1_among_common": int(a.sum()),
            "flagged_w2_among_common": int(b.sum()), "flagged_in_both": int((a & b).sum()),
            "jaccard_common": agreement(a, b)["jaccard"]}
    # which of the full-data reference outliers are active in both windows, and flagged in each?
    refS = pd.Series(ref, index=F.from_address)
    ref_both = [x for x in both if refS.get(x, False)]
    trow["reference_outliers_active_in_both"] = len(ref_both)
    trow["of_which_flagged_w1"] = int(per[w1].loc[ref_both, "noise"].sum()) if ref_both else 0
    trow["of_which_flagged_w2"] = int(per[w2].loc[ref_both, "noise"].sum()) if ref_both else 0
    pd.Series(trow).to_csv(f"{RESULTS}/s05_temporal_stability.csv")
    print(pd.Series(trow).to_string(), flush=True)
    ks_rows = []
    F1, F2 = build_features(tx[tx.window == w1]), build_features(tx[tx.window == w2])
    for c in tcols:
        ks = stats.ks_2samp(F1[c], F2[c])
        ks_rows.append({"feature": c, "median_w1": F1[c].median(), "median_w2": F2[c].median(),
                        "ks_D": ks.statistic, "p": ks.pvalue})
    pd.DataFrame(ks_rows).to_csv(f"{RESULTS}/s05_window_feature_shift.csv", index=False)
    print(pd.DataFrame(ks_rows).round(4).to_string(index=False))
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
