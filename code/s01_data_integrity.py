"""S01 - Dataset profile and integrity check against the Ethereum ledger.

Answers Reviewer A (data integrity Kaggle/BigQuery, time window) and
Reviewer B (exact extraction procedure, block range).
Verification uses a public Ethereum JSON-RPC node (read-only, public data).
"""
import json, time, sys, urllib.request
import numpy as np, pandas as pd
from common import load_transactions, RESULTS, DEFAULT_DATA

RPC = "https://ethereum-rpc.publicnode.com"
SEED = 2026
N_VERIFY = 300


def rpc_batch(calls, batch=20, pause=0.25, retries=4):
    """calls: list of (method, params). Returns list of results (None on failure)."""
    out = [None] * len(calls)
    for s in range(0, len(calls), batch):
        chunk = calls[s:s + batch]
        body = json.dumps([{"jsonrpc": "2.0", "id": s + i, "method": m, "params": p}
                           for i, (m, p) in enumerate(chunk)]).encode()
        for attempt in range(retries):
            try:
                req = urllib.request.Request(RPC, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    resp = json.loads(r.read())
                for item in resp:
                    out[item["id"]] = item.get("result")
                break
            except Exception as e:
                time.sleep(2 * (attempt + 1))
        time.sleep(pause)
    return out


def main(path=DEFAULT_DATA):
    tx = load_transactions(path)
    # exact integer Wei values as text (float conversion loses precision above 2**53)
    raw_value = pd.read_csv(path, usecols=["hash", "value"], dtype=str).set_index("hash")["value"]
    prof = {"rows": len(tx), "duplicate_hashes": int(tx["hash"].duplicated().sum()),
            "value_parse_failures": int(tx["value"].isna().sum()),
            "contract_creations(to_address null)": int((tx["to_address"] == "contract_creation").sum()),
            "zero_value_tx_share": float((tx["eth_value"] == 0).mean()),
            "unique_senders": int(tx["from_address"].nunique()),
            "unique_receivers": int(tx["to_address"].nunique())}
    win = []
    for w, g in tx.groupby("window"):
        g = g.sort_values("block_timestamp")
        win.append({"window": w, "tx": len(g), "first_utc": str(g.block_timestamp.iloc[0]),
                    "last_utc": str(g.block_timestamp.iloc[-1]),
                    "first_hash": g.hash.iloc[0], "last_hash": g.hash.iloc[-1],
                    "senders": int(g.from_address.nunique()),
                    "tx_per_hour_min": int(g.block_timestamp.dt.floor("h").value_counts().min()),
                    "tx_per_hour_max": int(g.block_timestamp.dt.floor("h").value_counts().max()),
                    "hours_covered": int(g.block_timestamp.dt.floor("h").nunique())})
    # --- block numbers of the first/last tx in each window
    calls = []
    for w in win:
        calls += [("eth_getTransactionByHash", [w["first_hash"]]), ("eth_getTransactionByHash", [w["last_hash"]])]
    res = rpc_batch(calls)
    for i, w in enumerate(win):
        w["first_block"] = int(res[2 * i]["blockNumber"], 16)
        w["last_block"] = int(res[2 * i + 1]["blockNumber"], 16)
        w["n_blocks_spanned"] = w["last_block"] - w["first_block"] + 1

    # --- record-level verification of a random sample
    samp = tx.sample(N_VERIFY, random_state=SEED)
    res = rpc_batch([("eth_getTransactionByHash", [h]) for h in samp.hash])
    blocks = sorted({int(r["blockNumber"], 16) for r in res if r})
    bres = rpc_batch([("eth_getBlockByNumber", [hex(b), False]) for b in blocks])
    bts = {b: int(r["timestamp"], 16) for b, r in zip(blocks, bres) if r}
    rows = []
    for (_, t), r in zip(samp.iterrows(), res):
        if not r:
            rows.append({"hash": t.hash, "found": False}); continue
        b = int(r["blockNumber"], 16)
        to_chain = (r.get("to") or "contract_creation").lower()
        rows.append({"hash": t.hash, "found": True, "block": b,
                     "from_ok": r["from"].lower() == t.from_address.lower(),
                     "to_ok": to_chain == str(t.to_address).lower(),
                     "value_ok": int(r["value"], 16) == int(raw_value[t.hash]),
                     "gas_ok": int(r["gas"], 16) == int(t.gas),
                     "gas_price_ok": int(r["gasPrice"], 16) == int(t.gas_price),
                     "timestamp_ok": bts.get(b) == int(t.block_timestamp.timestamp())})
    ver = pd.DataFrame(rows)
    ver.to_csv(f"{RESULTS}/s01_verification_sample.csv", index=False)
    checks = [c for c in ver.columns if c.endswith("_ok")] + ["found"]
    ver_summary = {c: f"{int(ver[c].fillna(False).sum())}/{len(ver)}" for c in checks}

    # --- coverage: how many on-chain tx exist in each window's block span
    cover = []
    for w in win:
        span = list(range(w["first_block"], w["last_block"] + 1))
        if len(span) <= 600:
            sel = span; mode = "all blocks"
        else:
            sel = list(np.linspace(span[0], span[-1], 120).round().astype(int)); mode = "120 evenly spaced blocks"
        cnt = rpc_batch([("eth_getBlockTransactionCountByNumber", [hex(b)]) for b in sel])
        c = np.array([int(x, 16) for x in cnt if x])
        est_total = c.mean() * len(span) if mode != "all blocks" else c.sum()
        cover.append({"window": w["window"], "count_mode": mode, "blocks_counted": int(len(c)),
                      "onchain_tx_in_span(est)": int(round(est_total)), "tx_in_dataset": w["tx"],
                      "coverage_share": w["tx"] / est_total})
    out = {"profile": prof, "windows": win, "verification_summary": ver_summary, "coverage": cover}
    with open(f"{RESULTS}/s01_data_integrity.json", "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main(*(sys.argv[1:2]))
