"""S06 - Verification worksheet for flagged entities (Reviewer A: transparent
verification protocol, all DBSCAN outliers, two annotators).

Adds objective on-chain facts from a public RPC node (account type via
eth_getCode, lifetime nonce) and leaves label columns for two independent
human annotators. Nothing is labelled automatically.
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
    for c in ["annotator1_public_label", "annotator1_category", "annotator2_public_label",
              "annotator2_category", "agreed_category", "notes"]:
        E[c] = ""
    E = E.sort_values(["n_methods", "total_sent_eth"], ascending=[False, False]).reset_index()
    E.insert(0, "rank", range(1, len(E) + 1))
    proto = pd.DataFrame({"Verification protocol (fill before using any label in the paper)": [
        "1. Two annotators work independently; do not look at each other's sheet until both are done.",
        "2. Open etherscan_url. Record the public name tag exactly as shown (e.g., 'Binance 14'); if none, write 'no public label'.",
        "3. Category (choose one): CEX wallet | MEV/arbitrage bot | market maker | bridge/relayer | DeFi protocol operator | "
        "token deployer/treasury | OTC/large holder | no public label - unclassified | other (explain in notes).",
        "4. Use only evidence visible on Etherscan (name tag, contract label of the main counterparties, funding source). "
        "Do not infer illicit activity.",
        "5. Afterwards compute agreement (Cohen's kappa) between annotator1_category and annotator2_category; resolve "
        "disagreements by discussion and record agreed_category.",
        "6. Report: number checked, number with a public label, kappa, and the list of unlabeled entities "
        "(these support or refute the 'previously unknown' wording).",
        f"Columns from code: features computed from the dataset; account_type_now and nonce_latest from a public RPC node "
        f"({RPC}) on {time.strftime('%Y-%m-%d')}."]})
    with pd.ExcelWriter(f"{RESULTS}/s06_entity_verification_sheet.xlsx") as xw:
        E.to_excel(xw, sheet_name="entities", index=False)
        proto.to_excel(xw, sheet_name="protocol", index=False)
    E.to_csv(f"{RESULTS}/s06_entity_verification_sheet.csv", index=False)
    print(len(E), "entities;", E.account_type_now.value_counts().to_dict())
    print(E[["rank", "from_address", "flagged_by", "total_sent_eth", "tx_count", "avg_gas_price_gwei",
             "account_type_now", "nonce_latest"]].head(40).to_string(index=False))


if __name__ == "__main__":
    main()
