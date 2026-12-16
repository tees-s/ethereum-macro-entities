"""S04 - Baselines, agreement with DBSCAN, statistical tests.

Methods (all on the same z-scored 6-feature matrix of 49,691 entities):
  DBSCAN (reference, from S03), Isolation Forest, LOF, HDBSCAN,
  One-Class SVM, Autoencoder (MLP reconstruction error), 1-D volume threshold.
Two regimes:
  native   - each method's own conventional threshold (contamination / nu = 0.002,
             1-D: total_sent_eth above the 99.8th percentile, HDBSCAN: its noise label)
  matched  - every score-based method flags exactly k = |DBSCAN noise| entities
Tests: McNemar (exact) DBSCAN vs 1-D threshold with Cohen's g / odds ratio,
Mann-Whitney U + Cliff's delta on entities flagged by only one of the two.
"""
import json, time
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import HDBSCAN
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor
from common import load_transactions, build_features, scale, agreement, top_k, FEATURES, RESULTS

SEED = 42
CONT = 0.002


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum(); lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def main():
    t0 = time.time()
    tx = load_transactions()
    F = build_features(tx)
    X = scale(F, FEATURES)
    ref = pd.read_csv(f"{RESULTS}/s03_reference_labels.csv")
    assert (ref.from_address.values == F.from_address.values).all()
    db = ref.dbscan_label.values == -1
    k = int(db.sum())
    n = len(X)
    print(f"entities={n}, DBSCAN noise k={k}", flush=True)

    scores, native, config = {}, {}, []

    m = IsolationForest(n_estimators=100, contamination=CONT, random_state=SEED).fit(X)
    scores["Isolation Forest"] = -m.score_samples(X); native["Isolation Forest"] = m.predict(X) == -1
    config.append(("Isolation Forest", f"n_estimators=100, max_samples=auto(256), contamination={CONT}, random_state={SEED}"))

    lof = LocalOutlierFactor(n_neighbors=20, contamination=CONT)
    native["LOF"] = lof.fit_predict(X) == -1; scores["LOF"] = -lof.negative_outlier_factor_
    config.append(("LOF", f"n_neighbors=20, metric=euclidean, contamination={CONT}"))
    print("IF/LOF done", round(time.time() - t0), flush=True)

    hd = HDBSCAN(min_cluster_size=15, min_samples=5).fit(X)
    native["HDBSCAN"] = hd.labels_ == -1
    scores["HDBSCAN"] = None  # label-based only (sklearn HDBSCAN exposes no outlier score)
    config.append(("HDBSCAN", "min_cluster_size=15, min_samples=5, metric=euclidean, cluster_selection_method=eom"))
    print("HDBSCAN done", round(time.time() - t0), "noise", int(native['HDBSCAN'].sum()),
          "clusters", int(hd.labels_.max() + 1), flush=True)

    # One-Class SVM: fitted on a random 10,000-entity subset (RBF kernel cost is O(n^2)),
    # then applied to all entities.
    rng = np.random.default_rng(SEED)
    sub = rng.choice(n, 10000, replace=False)
    oc = OneClassSVM(kernel="rbf", gamma="scale", nu=CONT).fit(X[sub])
    s = -oc.decision_function(X)
    scores["One-Class SVM"] = s; native["One-Class SVM"] = oc.predict(X) == -1
    config.append(("One-Class SVM", f"kernel=rbf, gamma=scale, nu={CONT}, fitted on 10,000 random entities (seed {SEED})"))
    print("OCSVM done", round(time.time() - t0), flush=True)

    ae = MLPRegressor(hidden_layer_sizes=(16, 3, 16), activation="relu", max_iter=300,
                      early_stopping=True, random_state=SEED).fit(X, X)
    err = ((ae.predict(X) - X) ** 2).mean(axis=1)
    scores["Autoencoder"] = err; native["Autoencoder"] = top_k(err, int(round(CONT * n)))
    config.append(("Autoencoder", f"MLP 6-16-3-16-6, ReLU, Adam, early_stopping, max_iter=300, random_state={SEED}; "
                                  f"top {CONT:.1%} reconstruction error"))
    print("AE done", round(time.time() - t0), flush=True)

    vol = F.total_sent_eth.values
    scores["1-D volume threshold"] = vol
    native["1-D volume threshold"] = vol > np.quantile(vol, 1 - CONT)
    config.append(("1-D volume threshold", "total_sent_eth > 99.8th percentile"))
    native["Rule: total_sent_eth > 100 ETH (v5 groups)"] = vol > 100

    rows = []
    for regime in ("native", "matched"):
        for name in native:
            if regime == "native":
                fl = native[name]
            else:
                if scores.get(name) is None:
                    continue
                fl = top_k(scores[name], k)
            r = agreement(fl, db); r.update(method=name, regime=regime); rows.append(r)
    A = pd.DataFrame(rows)[["regime", "method", "n_flagged", "n_ref", "overlap", "precision", "recall", "f1", "jaccard", "kappa"]]
    A.to_csv(f"{RESULTS}/s04_agreement_vs_dbscan.csv", index=False)
    print(A.round(3).to_string(index=False), flush=True)
    pd.DataFrame(config, columns=["method", "configuration"]).to_csv(f"{RESULTS}/s04_baseline_config.csv", index=False)

    # Pairwise Jaccard among all native flag sets (incl. DBSCAN)
    allf = {"DBSCAN": db, **native}
    names = list(allf)
    J = pd.DataFrame([[agreement(allf[a], allf[b])["jaccard"] for b in names] for a in names], index=names, columns=names)
    J.to_csv(f"{RESULTS}/s04_pairwise_jaccard_native.csv")

    # McNemar DBSCAN vs 1-D threshold (native regime)
    one = native["1-D volume threshold"]
    b = int((db & ~one).sum()); c = int((~db & one).sum())
    p = stats.binomtest(b, b + c, 0.5).pvalue if b + c else np.nan
    mc = {"b_dbscan_only": b, "c_threshold_only": c, "both": int((db & one).sum()),
          "neither": int((~db & ~one).sum()), "exact_mcnemar_p": p,
          "odds_ratio_b_over_c": (b / c) if c else np.inf,
          "cohens_g": abs(b / (b + c) - 0.5) if b + c else np.nan,
          "cohens_kappa": agreement(db, one)["kappa"]}
    # Do DBSCAN-only and threshold-only entities differ in behaviour?
    tests = []
    for col in ["avg_gas_price_gwei", "tx_count", "total_sent_eth", "avg_sent_per_tx", "max_sent_per_tx"]:
        a_ = F.loc[db & ~one, col].values; c_ = F.loc[~db & one, col].values
        if len(a_) >= 3 and len(c_) >= 3:
            u = stats.mannwhitneyu(a_, c_, alternative="two-sided")
            tests.append({"feature": col, "n_dbscan_only": len(a_), "n_threshold_only": len(c_),
                          "median_dbscan_only": np.median(a_), "median_threshold_only": np.median(c_),
                          "U": u.statistic, "p": u.pvalue, "cliffs_delta": cliffs_delta(a_, c_)})
    T = pd.DataFrame(tests); T.to_csv(f"{RESULTS}/s04_mwu_dbscan_only_vs_threshold_only.csv", index=False)
    with open(f"{RESULTS}/s04_mcnemar.json", "w") as fh:
        json.dump(mc, fh, indent=2, default=float)
    print(json.dumps(mc, indent=2, default=float)); print(T.round(4).to_string(index=False))

    # Isolation Forest contamination sensitivity + seed stability
    sens = []
    for cont in [0.0005, 0.001, 0.002, 0.005, 0.01, "auto"]:
        fl = IsolationForest(n_estimators=100, contamination=cont, random_state=SEED).fit_predict(X) == -1
        r = agreement(fl, db); r.update(contamination=cont); sens.append(r)
    S = pd.DataFrame(sens); S.to_csv(f"{RESULTS}/s04_iforest_contamination_sensitivity.csv", index=False)
    print(S.round(3).to_string(index=False))
    seed_rows = []
    base = native["Isolation Forest"]
    for sd in range(10):
        fl = IsolationForest(n_estimators=100, contamination=CONT, random_state=sd).fit_predict(X) == -1
        seed_rows.append({"seed": sd, "jaccard_vs_seed42": agreement(fl, base)["jaccard"],
                          "recall_of_dbscan": agreement(fl, db)["recall"], "n_flagged": int(fl.sum())})
    pd.DataFrame(seed_rows).to_csv(f"{RESULTS}/s04_iforest_seed_stability.csv", index=False)
    print(pd.DataFrame(seed_rows).describe().round(3).to_string())

    out = pd.DataFrame({"from_address": F.from_address, "dbscan": db, **{f"native_{k_}": v for k_, v in native.items()},
                        **{f"score_{k_}": v for k_, v in scores.items() if v is not None}})
    out.to_csv(f"{RESULTS}/s04_flags_and_scores.csv", index=False)
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
