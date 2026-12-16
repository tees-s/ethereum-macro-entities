"""S02 - Entity-level descriptive statistics (replaces TABLE I), Spearman
correlation, VIF (raw z-score and log1p configurations), extra candidate features.
"""
import numpy as np, pandas as pd
from scipy import stats
from common import load_transactions, build_features, scale, FEATURES, EXTRA_FEATURES, RESULTS


def describe(F, cols):
    rows = []
    for c in cols:
        s = F[c].astype(float).dropna()
        rows.append({"feature": c, "n": len(s), "mean": s.mean(), "sd": s.std(), "median": s.median(),
                     "p99": s.quantile(0.99), "p99_8": s.quantile(0.998), "max": s.max(),
                     "skewness": s.skew(), "excess_kurtosis": s.kurt()})
    return pd.DataFrame(rows)


def vif(X, names):
    out = []
    for j in range(X.shape[1]):
        y = X[:, j]
        A = np.column_stack([np.ones(len(X)), np.delete(X, j, axis=1)])
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1 - ((y - A @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out.append({"feature": names[j], "R2_on_others": r2, "VIF": np.inf if r2 >= 1 else 1 / (1 - r2)})
    return pd.DataFrame(out)


def main():
    tx = load_transactions()
    F = build_features(tx, extras=True)
    F.to_csv(f"{RESULTS}/s02_entity_features.csv", index=False)
    print("entities:", len(F))

    d_all = describe(F, FEATURES + EXTRA_FEATURES); d_all.insert(0, "scope", "all windows")
    per = []
    for w, g in tx.groupby("window"):
        dw = describe(build_features(g), FEATURES); dw.insert(0, "scope", w); per.append(dw)
    D = pd.concat([d_all] + per)
    D.to_csv(f"{RESULTS}/s02_descriptives.csv", index=False)
    print(D.round(4).to_string(index=False))

    # Spearman correlation (6 features + extras)
    S = F[FEATURES + EXTRA_FEATURES].corr(method="spearman")
    S.to_csv(f"{RESULTS}/s02_spearman.csv")
    print(S.round(2).to_string())

    # VIF on the clustering input (z-scored) and the log1p alternative
    V = []
    for log in (False, True):
        v = vif(scale(F, FEATURES, log=log), FEATURES); v.insert(0, "config", "log1p+z" if log else "raw z-score")
        V.append(v)
    V = pd.concat(V)
    V.to_csv(f"{RESULTS}/s02_vif.csv", index=False)
    print(V.round(3).to_string(index=False))

    # Share of entities with a single transaction (relevant to active_days / gaps)
    misc = {"single_tx_entities_share": float((F.tx_count == 1).mean()),
            "entities_active_both_windows": int((F.active_days == 2).sum()),
            "senders_also_receivers": int(F.from_address.isin(set(tx.to_address)).sum())}
    pd.Series(misc).to_csv(f"{RESULTS}/s02_misc.csv")
    print(misc)


if __name__ == "__main__":
    main()
