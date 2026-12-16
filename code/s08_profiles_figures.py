"""S08 - Normal vs DBSCAN-outlier profile (replaces TABLE III, which in v5 was
grouped by a total_sent_eth > 100 ETH rule) and regenerated figures, all
grouped by the reference DBSCAN labels.
"""
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from common import load_transactions, build_features, FEATURES, RESULTS


def cliffs_delta_large(a, b):
    """Cliff's delta via ranks (exact, O((n+m) log(n+m)))."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = stats.rankdata(np.concatenate([a, b]))
    ra = r[:len(a)].sum()
    u = ra - len(a) * (len(a) + 1) / 2
    return 2 * u / (len(a) * len(b)) - 1


def main():
    F = build_features(load_transactions())
    lab = pd.read_csv(f"{RESULTS}/s03_reference_labels.csv")["dbscan_label"].values
    F["group"] = np.where(lab == -1, "Outlier (DBSCAN noise)", "Normal")
    out, nor = F[F.group != "Normal"], F[F.group == "Normal"]
    rows = []
    for c in FEATURES:
        u = stats.mannwhitneyu(out[c], nor[c], alternative="two-sided")
        rows.append({"feature": c, "mean_normal": nor[c].mean(), "mean_outlier": out[c].mean(),
                     "median_normal": nor[c].median(), "median_outlier": out[c].median(),
                     "mwu_p": u.pvalue, "cliffs_delta": cliffs_delta_large(out[c], nor[c])})
    T = pd.DataFrame(rows)
    T.to_csv(f"{RESULTS}/s08_normal_vs_outlier.csv", index=False)
    counts = F.group.value_counts()
    print(counts.to_string()); print((100 * counts / len(F)).round(3).to_string())
    print(T.to_string(index=False))

    pal = {"Normal": "#4C72B0", "Outlier (DBSCAN noise)": "#C44E52"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, c in zip(axes.flat, FEATURES):
        d = F[[c, "group"]].copy(); d[c] = d[c] + 1e-6
        sns.boxplot(data=d, x="group", y=c, hue="group", palette=pal, ax=ax, legend=False, fliersize=1.5)
        ax.set_yscale("log"); ax.set_xlabel(""); ax.set_title(c)
    fig.suptitle("Feature distributions, Normal vs DBSCAN outliers (log scale, +1e-6)", y=1.0)
    fig.tight_layout(); fig.savefig(f"{RESULTS}/fig_grouped_boxplot_dbscan.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    plt.figure(figsize=(8, 6))
    s = pd.concat([nor.sample(min(5000, len(nor)), random_state=42), out])
    sns.scatterplot(data=s, x=s.avg_sent_per_tx + 1e-6, y=s.avg_gas_price_gwei, hue="group", palette=pal,
                    style="group", s=18, alpha=0.6)
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel("avg_sent_per_tx (ETH, log, +1e-6)"); plt.ylabel("avg_gas_price_gwei (log)")
    plt.title(f"5,000 random Normal entities and all {len(out)} DBSCAN outliers")
    plt.tight_layout(); plt.savefig(f"{RESULTS}/fig_scatter_dbscan.png", dpi=300); plt.close()

    plt.figure(figsize=(7, 6))
    sns.heatmap(F[FEATURES].corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True)
    plt.title("Spearman correlation of entity features (n = %s)" % f"{len(F):,}")
    plt.tight_layout(); plt.savefig(f"{RESULTS}/fig_spearman.png", dpi=300); plt.close()


if __name__ == "__main__":
    main()
