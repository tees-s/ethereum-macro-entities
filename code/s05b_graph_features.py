"""S05b - Basic transaction-graph metrics as additional features (Reviewer A: network topology).

Directed address graph from the 100,000 sampled transactions (sender -> receiver;
the 63 contract-creation transactions have no receiver and are left out of the graph).
For each sender we compute
  out_degree  : number of distinct receivers,
  in_degree   : number of distinct senders that sent to this address within the sample,
  pagerank    : PageRank (damping 0.85) on the transaction-count-weighted graph.
DBSCAN (min_samples = 5, Kneedle eps) is then re-run with the six reference
features plus these three, and the outlier set is compared with the reference.
The graph is a fragment of the Ethereum graph (sample coverage 2.8% / 66%), so
these metrics describe the sample, not the network.
"""
import numpy as np, pandas as pd
import scipy.sparse as sp
from scipy import stats
from common import load_transactions, build_features, scale, dbscan_noise, agreement, FEATURES, RESULTS


def pagerank(W, d=0.85, tol=1e-12, max_iter=500):
    n = W.shape[0]
    out = np.asarray(W.sum(axis=1)).ravel()
    dangling = out == 0
    inv = np.zeros(n); inv[~dangling] = 1.0 / out[~dangling]
    P = sp.diags(inv) @ W            # row-stochastic for non-dangling rows
    r = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        r_new = d * (P.T @ r + r[dangling].sum() / n) + (1 - d) / n
        if np.abs(r_new - r).sum() < tol:
            return r_new
        r = r_new
    return r


def main():
    tx = load_transactions()
    F = build_features(tx)
    e = tx[tx.to_address != "contract_creation"]
    nodes = pd.Index(pd.unique(pd.concat([e.from_address, e.to_address, F.from_address])))
    u = nodes.get_indexer(e.from_address); v = nodes.get_indexer(e.to_address)
    W = sp.coo_matrix((np.ones(len(u)), (u, v)), shape=(len(nodes), len(nodes))).tocsr()
    W.sum_duplicates()
    B = W.copy(); B.data[:] = 1.0
    pr = pagerank(W)
    idx = nodes.get_indexer(F.from_address)
    F["out_degree"] = np.asarray(B.sum(axis=1)).ravel()[idx]
    F["in_degree"] = np.asarray(B.sum(axis=0)).ravel()[idx]
    F["pagerank"] = pr[idx]

    ref = pd.read_csv(f"{RESULTS}/s03_reference_labels.csv").set_index("from_address")["dbscan_label"].reindex(F.from_address).values == -1
    rows = []
    for name, cols in {"6 features + out_degree, in_degree, pagerank": FEATURES + ["out_degree", "in_degree", "pagerank"],
                       "6 features + pagerank": FEATURES + ["pagerank"]}.items():
        X = scale(F, cols)
        noise, eps = dbscan_noise(X, 5)
        r = agreement(noise, ref); r.update(config=name, eps=eps); rows.append(r)
        print(name, r, flush=True)
    R = pd.DataFrame(rows)
    # how the reference outliers sit in the graph
    top1 = F.pagerank >= F.pagerank.quantile(0.99)
    summ = dict(graph_nodes=len(nodes), graph_edges_distinct=int(B.nnz),
                senders_with_in_degree_gt0=int((F.in_degree > 0).sum()),
                outliers_in_top1pct_pagerank=int((top1 & ref).sum()),
                outliers_with_in_degree_gt0=int(((F.in_degree > 0) & ref).sum()),
                median_out_degree_outliers=float(F.out_degree[ref].median()),
                median_out_degree_others=float(F.out_degree[~ref].median()),
                mwu_p_pagerank=float(stats.mannwhitneyu(F.pagerank[ref], F.pagerank[~ref]).pvalue),
                spearman_outdeg_txcount=float(stats.spearmanr(F.out_degree, F.tx_count).statistic))
    print(summ)
    R.to_csv(f"{RESULTS}/s05b_graph_feature_configs.csv", index=False)
    pd.Series(summ).to_csv(f"{RESULTS}/s05b_graph_summary.csv")


if __name__ == "__main__":
    main()
