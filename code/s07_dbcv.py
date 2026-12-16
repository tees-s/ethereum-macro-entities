"""S07 - DBCV (Moulavi et al., SDM 2014) for the reference DBSCAN partition.

Noise points are excluded from clusters but counted in the size weighting,
as in the original definition. Exact computation (no subsampling).
"""
import json, time
import numpy as np, pandas as pd
from common import load_transactions, build_features, scale, mreach_mst, FEATURES, RESULTS

CHUNK = 64


def apts_core(Xc):
    """All-points core distance of every point within its cluster."""
    n, d = Xc.shape
    out = np.zeros(n)
    if n < 2:
        return out
    for s in range(0, n, CHUNK):
        diff = Xc[s:s + CHUNK, None, :] - Xc[None, :, :]
        dist = np.sqrt((diff ** 2).sum(axis=2))
        with np.errstate(divide="ignore"):
            inv = np.where(dist > 0, (1.0 / dist) ** d, 0.0)
        out[s:s + CHUNK] = (inv.sum(axis=1) / (n - 1)) ** (-1.0 / d)
    out[~np.isfinite(out)] = 0.0
    return out


def dbcv(X, labels):
    clusters = [c for c in np.unique(labels) if c != -1]
    info = {}
    for c in clusters:
        idx = np.where(labels == c)[0]
        Xc = X[idx]
        core = apts_core(Xc)
        if len(idx) >= 2:
            us, vs, ws = mreach_mst(Xc, core)
            deg = np.bincount(np.concatenate([us, vs]), minlength=len(idx))
            internal = deg > 1
            int_edges = internal[us] & internal[vs]
            dsc = ws[int_edges].max() if int_edges.any() else ws.max()
            if not internal.any():
                internal[:] = True
        else:
            dsc, internal = 0.0, np.ones(1, bool)
        info[c] = dict(idx=idx, core=core, internal=internal, dsc=float(dsc))
        print(f"cluster {c}: n={len(idx)} DSC={dsc:.4f}", flush=True)
    res = []
    for c in clusters:
        a = info[c]
        Xa, ca = X[a["idx"][a["internal"]]], a["core"][a["internal"]]
        dspc = np.inf
        for o in clusters:
            if o == c:
                continue
            b = info[o]
            Xb, cb = X[b["idx"][b["internal"]]], b["core"][b["internal"]]
            small, big, cs, cbg = (Xa, Xb, ca, cb) if len(Xa) <= len(Xb) else (Xb, Xa, cb, ca)
            for s in range(0, len(small), CHUNK):
                d = np.sqrt(((small[s:s + CHUNK, None, :] - big[None, :, :]) ** 2).sum(axis=2))
                m = np.maximum(np.maximum(d, cs[s:s + CHUNK, None]), cbg[None, :])
                dspc = min(dspc, float(m.min()))
        v = (dspc - a["dsc"]) / max(dspc, a["dsc"]) if np.isfinite(dspc) else np.nan
        res.append({"cluster": int(c), "size": len(a["idx"]), "DSC": a["dsc"], "min_DSPC": dspc, "validity": v})
    R = pd.DataFrame(res)
    score = float((R["size"] / len(X) * R["validity"]).sum())
    return score, R


def main():
    t0 = time.time()
    F = build_features(load_transactions())
    X = scale(F, FEATURES)
    lab = pd.read_csv(f"{RESULTS}/s03_reference_labels.csv")["dbscan_label"].values
    score, R = dbcv(X, lab)
    R.to_csv(f"{RESULTS}/s07_dbcv_clusters.csv", index=False)
    out = {"DBCV_reference_dbscan": score, "n_clusters": int(len(R)), "n_noise": int((lab == -1).sum()),
           "seconds": round(time.time() - t0)}
    json.dump(out, open(f"{RESULTS}/s07_dbcv.json", "w"), indent=2)
    print(R.to_string(index=False)); print(out)


if __name__ == "__main__":
    main()
