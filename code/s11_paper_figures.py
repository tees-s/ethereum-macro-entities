"""S11 - Figures for manuscript v6, drawn at single-column width (3.4 in) from the result files.

Fig. 1  feature distributions, other senders vs DBSCAN outliers
Fig. 2  Spearman correlation of the six features
Fig. 3  sorted 5-NN distance curve with the Kneedle eps
Fig. 4  number of DBSCAN noise points over the (min_samples, eps) grid
Fig. 5  total ETH sent vs average gas price, outliers highlighted

Palette: categorical slots 1-2 (blue #257de0, orange #f47230) of the validated
default palette; sequential blue ramp for magnitude; blue-gray-red diverging for
correlations. Text in neutral inks, never in series colours.
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from common import FEATURES, RESULTS

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIV = ["#1757ac", "#6aabf1", "#efefef", "#f08a8a", "#c42b2c"]
W = 3.4  # single column, inches
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.dpi": 600, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
LABEL = {"tx_count": "tx_count", "total_sent_eth": "total_sent_eth (ETH)", "active_days": "active_days",
         "avg_sent_per_tx": "avg_sent_per_tx (ETH)", "max_sent_per_tx": "max_sent_per_tx (ETH)",
         "avg_gas_price_gwei": "avg_gas_price_gwei (Gwei)"}


def load():
    F = pd.read_csv(f"{RESULTS}/s02_entity_features.csv")
    L = pd.read_csv(f"{RESULTS}/s03_reference_labels.csv")
    F = F.merge(L, on="from_address")
    F["outlier"] = F.dbscan_label == -1
    return F


def fig1(F):
    fig, axes = plt.subplots(2, 3, figsize=(W, 2.9))
    groups = [("Other", ~F.outlier, BLUE), ("Outlier", F.outlier, ORANGE)]
    for ax, c in zip(axes.ravel(), FEATURES):
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        if c == "active_days":
            shares = [100 * (F.loc[m, c] == 2).mean() for _, m, _ in groups]
            ax.bar([0, 1], shares, color=[g[2] for g in groups], width=0.55)
            for i, s in enumerate(shares):
                ax.text(i, s + 2, f"{s:.1f}%", ha="center", va="bottom", fontsize=6, color=INK)
            ax.set_ylim(0, 75)
        else:
            data = [F.loc[m, c].values + 1e-6 for _, m, _ in groups]
            bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                            flierprops=dict(marker="o", markersize=1.2, markeredgewidth=0, alpha=0.5),
                            medianprops=dict(color=INK, lw=0.9), whiskerprops=dict(color=INK2, lw=0.6),
                            capprops=dict(color=INK2, lw=0.6), boxprops=dict(lw=0.5, edgecolor=INK2))
            for patch, fl, (_, _, col) in zip(bp["boxes"], bp["fliers"], groups):
                patch.set_facecolor(col); fl.set_markerfacecolor(col)
            ax.set_yscale("log")
        ax.set_xticks([0, 1] if c == "active_days" else [1, 2])
        ax.set_xticklabels(["Other", "Outlier"])
        ax.set_title(c if c != "active_days" else "active_days: % in both", pad=3, fontsize=6.5)
    fig.text(0.5, 0.005, "Log scale; 10⁻⁶ added to show zero values. Other n = 49,630; outlier n = 61.",
             ha="center", va="bottom", fontsize=5.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1), w_pad=0.4, h_pad=0.6)
    fig.savefig(f"{RESULTS}/fig1_feature_distributions.png"); plt.close(fig)


def fig2():
    S = pd.read_csv(f"{RESULTS}/s02_spearman.csv", index_col=0).loc[FEATURES, FEATURES]
    cmap = LinearSegmentedColormap.from_list("div", DIV)
    fig, ax = plt.subplots(figsize=(W, 2.75))
    im = ax.imshow(S.values, cmap=cmap, norm=TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1))
    for i in range(6):
        for j in range(6):
            v = S.values[i, j]
            ax.text(j, i, (f"{v:.2f}" if abs(v) >= 0.005 else "0.00"), ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.6 else INK)
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(FEATURES, rotation=35, ha="right"); ax.set_yticklabels(FEATURES)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6, length=2)
    cb.set_label("Spearman ρ", fontsize=6); cb.outline.set_linewidth(0.4)
    fig.tight_layout(); fig.savefig(f"{RESULTS}/fig2_spearman.png"); plt.close(fig)


def fig3():
    KD = np.load(f"{RESULTS}/s03_knn_distances.npy")
    k = np.sort(KD[:, 4])
    eps = float(pd.read_csv(f"{RESULTS}/s03b_minsamples_stability.csv").set_index("min_samples").loc[5, "kneedle_eps"])
    zero = int((k <= 1e-6).sum())
    rank = np.arange(1, len(k) + 1)
    keep = k > 1e-6
    fig, ax = plt.subplots(figsize=(W, 2.1))
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.plot(rank[keep], k[keep], color=BLUE, lw=1.4)
    ax.axhline(eps, color=INK2, lw=0.8, ls="--")
    knee = int(np.searchsorted(k, eps))
    ax.plot([knee], [eps], "o", ms=4.5, color=BLUE, mec="white", mew=1, zorder=3)
    ax.annotate(f"Kneedle \u03b5 = {eps:.3f} (rank {knee:,} of {len(k):,})", xy=(knee, eps),
                xytext=(0.04, 0.55), textcoords="axes fraction", fontsize=6, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    ax.text(0.04, 0.42, f"{zero:,} senders with distance \u2264 10\u207b\u2076 (duplicate profiles) not shown",
            transform=ax.transAxes, fontsize=5.5, color=INK2)
    ax.set_yscale("log"); ax.set_xlim(0, len(k) * 1.02)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.set_xlabel("Senders sorted by distance to their 5th nearest neighbour")
    ax.set_ylabel("5-NN distance (z-space)")
    fig.tight_layout(); fig.savefig(f"{RESULTS}/fig3_kdistance.png"); plt.close(fig)


def fig4():
    G = pd.read_csv(f"{RESULTS}/s03_eps_minsamples_grid.csv")
    grid = sorted(set(G.loc[~G.is_kneedle_eps, "eps"].round(4)))
    ms_list = sorted(G.min_samples.unique())
    M = np.array([[int(G[(G.min_samples == m) & (G.eps.round(4) == e)].n_noise.iloc[0]) for e in grid] for m in ms_list])
    K = G[G.is_kneedle_eps].set_index("min_samples")
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(W, 2.15))
    im = ax.imshow(M, cmap=cmap, norm=LogNorm(vmin=max(1, M.min()), vmax=M.max()), aspect="auto")
    thr = np.exp((np.log(max(1, M.min())) + np.log(M.max())) / 2)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:,}", ha="center", va="center", fontsize=5.2,
                    color="white" if M[i, j] > thr else INK)
    ax.set_xticks(range(len(grid))); ax.set_xticklabels([f"{e:g}" for e in grid])
    ax.set_yticks(range(len(ms_list)))
    ax.set_yticklabels([f"{m}  (Kneedle ε {K.loc[m, 'eps']:.2f}: {int(K.loc[m, 'n_noise'])})" for m in ms_list])
    ax.set_xlabel("ε"); ax.set_ylabel("min_samples")
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=5.5, length=2)
    tks = [t for t in (50, 100, 200, 500) if M.min() <= t <= M.max()]
    cb.set_ticks(tks); cb.set_ticklabels([str(t) for t in tks]); cb.ax.minorticks_off()
    cb.set_label("noise points (log)", fontsize=6); cb.outline.set_linewidth(0.4)
    fig.tight_layout(); fig.savefig(f"{RESULTS}/fig4_noise_grid.png"); plt.close(fig)


def fig5(F):
    rng = np.random.default_rng(42)
    oth = F[~F.outlier].iloc[rng.choice((~F.outlier).sum(), 5000, replace=False)]
    out = F[F.outlier]
    fig, ax = plt.subplots(figsize=(W, 2.5))
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.scatter(oth.total_sent_eth + 1e-6, oth.avg_gas_price_gwei, s=3, color=BLUE, alpha=0.35,
               linewidths=0, label="Other senders (random 5,000)")
    ax.scatter(out.total_sent_eth + 1e-6, out.avg_gas_price_gwei, s=14, color=ORANGE,
               edgecolors="white", linewidths=0.6, label="DBSCAN outliers (all 61)", zorder=3)
    ax.axvline(100, color=INK2, lw=0.6, ls="--"); ax.axhline(20, color=INK2, lw=0.6, ls="--")
    ax.text(115, 260, "100 ETH", fontsize=5.5, color=INK2, va="top")
    ax.text(1.5e-6, 22, "20 Gwei", fontsize=5.5, color=INK2, va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("total_sent_eth (ETH, log; 10⁻⁶ added)")
    ax.set_ylabel("avg_gas_price_gwei (Gwei, log)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=2, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(); fig.savefig(f"{RESULTS}/fig5_value_vs_gas.png"); plt.close(fig)


if __name__ == "__main__":
    F = load()
    fig1(F); fig2(); fig3(); fig5(F)
    import os
    if os.path.exists(f"{RESULTS}/s03_eps_minsamples_grid.csv"):
        fig4()
    print("figures written")
