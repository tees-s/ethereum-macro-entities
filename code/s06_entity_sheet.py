"""S06 - On-chain facts for the flagged senders (Reviewer A: transparent verification protocol).

For every sender flagged by DBSCAN or Isolation Forest, reads the account type (eth_getCode) and the
current nonce from a public RPC node and adds the Etherscan link. Nothing is labelled here: the
Etherscan name tags of the DBSCAN outliers are recorded by hand in the sheet made by s06b and are
categorized by the fixed rule in s06c.
Output: results/s06_entity_verification_sheet.csv
"""
import json, time, urllib.request
import numpy as np, pandas as pd
from common import load_transactions, build_features, RESULTS

RPC = "https://ethereum-rpc.publicnode.com"


def rpc_batch(calls, batch=20):
    out = [None] * len(calls)
    for s in range(0, len(calls), batch):
        body = json.dumps([{"jsonrpc": "2.0", "id": s + i, "method": m, "params": p}
                           for i, (m, p) in enumerate(calls[s:s + batch])]).encode()
        for attempt in range(4):
            try:
                req = urllib.request.Request(RPC, data=body, headers={"Content-Type": "application/json"})
                for item in json.loads(urllib.request.urlopen(req, timeout=60).read()):
                    out[item["id"]] = item.get("result")
                break
            except Exception:
                time.sleep(2 * (attempt + 1))
        time.sleep(0.25)
    return out


def main():
    tx = load_transactions()
    F = build_features(tx, extras=True).set_index("from_address")
    fl = pd.read_csv(f"{RESULTS}/s04_flags_and_scores.csv").set_index("from_address")
    flag_cols = {"dbscan": "DBSCAN", "native_Isolation Forest": "IF", "native_LOF": "LOF",
                 "native_HDBSCAN": "HDBSCAN", "native_One-Class SVM": "OCSVM",
                 "native_Autoencoder": "AE", "native_1-D volume threshold": "1D"}
    sel = fl.index[fl["dbscan"] | fl["native_Isolation Forest"]]
    E = F.loc[sel].copy()
    E["flagged_by"] = [", ".join(v for k, v in flag_cols.items() if fl.at[a, k]) for a in sel]
    E["n_methods"] = [int(sum(bool(fl.at[a, k]) for k in flag_cols)) for a in sel]
    E["windows_active"] = tx[tx.from_address.isin(sel)].groupby("from_address").window.apply(
        lambda s: " + ".join(sorted(set(s)))).reindex(sel).values
    addrs = list(E.index)
    code = rpc_batch([("eth_getCode", [a, "latest"]) for a in addrs])
    nonce = rpc_batch([("eth_getTransactionCount", [a, "latest"]) for a in addrs])
    E["account_type_now"] = ["EOA" if c in ("0x", None) else ("EOA + EIP-7702 delegation" if str(c).startswith("0xef0100") else "contract")
                             for c in code]
    E["nonce_latest"] = [int(n, 16) if n else None for n in nonce]
    E["etherscan_url"] = [f"https://etherscan.io/address/{a}" for a in addrs]
    E["checked_on_utc"] = time.strftime("%Y-%m-%d", time.gmtime())       # nonce changes over time
    E = E.sort_values(["n_methods", "total_sent_eth"], ascending=[False, False]).reset_index()
    E.insert(0, "rank", range(1, len(E) + 1))
    E.to_csv(f"{RESULTS}/s06_entity_verification_sheet.csv", index=False)
    print(len(E), "entities;", E.account_type_now.value_counts().to_dict())
    print(E[["rank", "from_address", "flagged_by", "total_sent_eth", "tx_count", "avg_gas_price_gwei",
             "account_type_now", "nonce_latest"]].head(40).to_string(index=False))


if __name__ == "__main__":
    main()
