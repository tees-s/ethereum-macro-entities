"""Shared helpers for the analysis scripts (s01 ... s11).

Everything here is deterministic given the input CSV and the seeds passed in.
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from kneed import KneeLocator

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.normpath(os.path.join(HERE, "..", "data", "eth_transactions_2025Q3_100k.csv"))
RESULTS = os.path.normpath(os.path.join(HERE, "..", "results"))
os.makedirs(RESULTS, exist_ok=True)

# The six entity-level features used in the manuscript (unchanged).
FEATURES = ["tx_count", "total_sent_eth", "active_days",
            "avg_sent_per_tx", "max_sent_per_tx", "avg_gas_price_gwei"]
# Extra candidate features examined in the feature analysis (Reviewer A).
EXTRA_FEATURES = ["n_unique_receivers", "zero_value_share", "median_gap_sec"]


def load_transactions(path=DEFAULT_DATA):
    """Load raw transactions and apply the manuscript's cleaning steps."""
    df = pd.read_csv(path)
    df["to_address"] = df["to_address"].fillna("contract_creation")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["block_timestamp"] = pd.to_datetime(df["block_timestamp"].str.replace(" UTC", ""), utc=True)
    df["eth_value"] = df["value"].astype(float) / (10 ** 18)        # Wei -> ETH
    df["gas_price_gwei"] = df["gas_price"].astype(float) / (10 ** 9)  # Wei -> Gwei
    df["block_date"] = df["block_timestamp"].dt.date
    df["window"] = df["block_date"].astype(str)
    return df


def build_features(tx, extras=False):
    """Aggregate transactions to sender (from_address) entities."""
    g = tx.groupby("from_address")
    f = pd.DataFrame({
        "tx_count": g.size(),
        "total_sent_eth": g["eth_value"].sum(),
        "active_days": g["block_date"].nunique(),
        "avg_sent_per_tx": g["eth_value"].mean(),
        "max_sent_per_tx": g["eth_value"].max(),
        "avg_gas_price_gwei": g["gas_price_gwei"].mean(),
    })
    if extras:
        f["n_unique_receivers"] = g["to_address"].nunique()
        f["zero_value_share"] = g["eth_value"].apply(lambda s: float((s == 0).mean()))
        ts = tx.sort_values("block_timestamp")
        gaps = ts.groupby("from_address")["block_timestamp"].apply(
            lambda s: s.diff().dt.total_seconds().median() if len(s) > 1 else np.nan)
        f["median_gap_sec"] = gaps.reindex(f.index)
    return f.reset_index()


def scale(F, cols, log=False):
    """z-score (optionally after log1p) the chosen feature columns."""
    X = F[cols].astype(float).values
    if log:
        X = np.log1p(X)
    return StandardScaler().fit_transform(X)


def knn_distances(X, kmax):
    """Sorted distances to the kmax nearest neighbours (the point itself included)."""
    d, _ = KDTree(X).query(X, k=kmax)
    return d


def kneedle_eps(kdist_k):
    """Kneedle elbow of the sorted k-distance curve (same settings as the original code)."""
    k_sorted = np.sort(kdist_k)
    kn = KneeLocator(range(len(k_sorted)), k_sorted, S=1.0, curve="convex", direction="increasing")
    return (float(k_sorted[kn.knee]) if kn.knee is not None else None), k_sorted


def mreach_mst(X, core):
    """Prim's MST over the mutual-reachability distance max(core_a, core_b, d_ab).

    O(n^2) time, O(n) memory. Cutting this tree at eps gives exactly the
    connected groups of DBSCAN core points for that eps.
    """
    n = len(X)
    in_tree = np.zeros(n, dtype=bool)
    key = np.full(n, np.inf)
    parent = np.full(n, -1)
    cur = 0
    in_tree[0] = True
    us = np.empty(n - 1, dtype=np.int64)
    vs = np.empty(n - 1, dtype=np.int64)
    ws = np.empty(n - 1)
    for i in range(n - 1):
        d = np.sqrt(((X - X[cur]) ** 2).sum(axis=1))
        np.maximum(d, core, out=d)
        if core[cur] > 0:
            np.maximum(d, core[cur], out=d)
        upd = (d < key) & ~in_tree
        key[upd] = d[upd]
        parent[upd] = cur
        nxt = int(np.argmin(key))
        us[i], vs[i], ws[i] = parent[nxt], nxt, key[nxt]
        in_tree[nxt] = True
        key[nxt] = np.inf
        cur = nxt
    return us, vs, ws


def dbscan_exact(X, core_d, mst, eps):
    """Exact DBSCAN labels (noise = -1) for one eps, given the core distances
    for the chosen min_samples and the matching mutual-reachability MST.

    core point: core_d <= eps (core_d = distance to the min_samples-th neighbour,
    self included, i.e. the sklearn definition). Border points join the cluster of
    their nearest core point within eps; everything else is noise.
    """
    n = len(X)
    us, vs, ws = mst
    core = core_d <= eps
    keep = ws <= eps
    g = coo_matrix((np.ones(keep.sum()), (us[keep], vs[keep])), shape=(n, n))
    _, comp = connected_components(g, directed=False)
    labels = np.full(n, -1, dtype=np.int64)
    if core.any():
        core_idx = np.where(core)[0]
        _, lab = np.unique(comp[core_idx], return_inverse=True)
        labels[core_idx] = lab
        non = np.where(~core)[0]
        if len(non):
            dist, nn = KDTree(X[core_idx]).query(X[non], k=1)
            ok = dist[:, 0] <= eps
            labels[non[ok]] = labels[core_idx[nn[ok, 0]]]
    return labels


class DBSCANFromTree:
    """Exact DBSCAN for many eps values from one mutual-reachability
    single-linkage tree (scikit-learn's compiled HDBSCAN implementation).

    For a fixed min_samples, cutting the single-linkage tree of the
    mutual-reachability graph at eps groups the DBSCAN core points exactly as
    DBSCAN does (Campello et al., 2013); scikit-learn exposes this as
    HDBSCAN.dbscan_clustering. Border points are then attached to their nearest
    core point within eps. Equivalent to sklearn.cluster.DBSCAN (validated in S03).
    """

    def __init__(self, X, min_samples, kd=None):
        from sklearn.cluster import HDBSCAN
        self.X = X
        self.ms = min_samples
        self.kd = kd if kd is not None else knn_distances(X, min_samples)[:, min_samples - 1]
        self.h = HDBSCAN(min_samples=min_samples, min_cluster_size=2, metric="euclidean").fit(X)

    def labels(self, eps):
        X, kd = self.X, self.kd
        core = kd <= eps
        # nextafter makes the tree cut inclusive (DBSCAN uses distance <= eps)
        star = self.h.dbscan_clustering(cut_distance=np.nextafter(eps, np.inf), min_cluster_size=2)
        labels = np.full(len(X), -1, dtype=np.int64)
        labels[core] = star[core]
        lone = core & (labels == -1)          # isolated core points form their own cluster
        if lone.any():
            labels[lone] = labels.max() + 1 + np.arange(lone.sum())
        if core.any():
            _, labels[core] = np.unique(labels[core], return_inverse=True)
            core_idx = np.where(core)[0]
            non = np.where(~core)[0]
            if len(non):
                dist, nn = KDTree(X[core_idx]).query(X[non], k=1)
                ok = dist[:, 0] <= eps
                labels[non[ok]] = labels[core_idx[nn[ok, 0]]]
        return labels


def dbscan_noise(X, min_samples, eps=None, kd=None):
    """DBSCAN noise flags only (no cluster ids), exact and fast.

    A point is noise iff it is not a core point and no core point lies within eps.
    Same core definition as sklearn (min_samples counts the point itself).
    If eps is None the Kneedle elbow of the k-distance curve is used.
    Returns (noise_flags, eps).
    """
    if kd is None:
        kd = knn_distances(X, min_samples)[:, min_samples - 1]
    if eps is None:
        eps, _ = kneedle_eps(kd)
    core = kd <= eps
    noise = np.zeros(len(X), dtype=bool)
    non = np.where(~core)[0]
    if len(non) and core.any():
        dist, _ = KDTree(X[core]).query(X[non], k=1)
        noise[non] = dist[:, 0] > eps
    elif len(non):
        noise[non] = True
    return noise, eps


def agreement(flag_a, flag_ref):
    """Set agreement of boolean flag vectors a vs a reference."""
    a, r = np.asarray(flag_a, bool), np.asarray(flag_ref, bool)
    inter = int((a & r).sum())
    na, nr = int(a.sum()), int(r.sum())
    union = int((a | r).sum())
    prec = inter / na if na else np.nan
    rec = inter / nr if nr else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (na and nr and (prec + rec) > 0) else np.nan
    n = len(a)
    po = ((a == r).sum()) / n
    pe = (na / n) * (nr / n) + (1 - na / n) * (1 - nr / n)
    kappa = (po - pe) / (1 - pe) if pe < 1 else np.nan
    return dict(n_flagged=na, n_ref=nr, overlap=inter, precision=prec, recall=rec,
                f1=f1, jaccard=inter / union if union else np.nan, kappa=kappa)


def top_k(scores, k):
    """Boolean flags for the k largest scores (ties broken by index order)."""
    idx = np.argsort(-np.asarray(scores), kind="stable")[:k]
    out = np.zeros(len(scores), dtype=bool)
    out[idx] = True
    return out
