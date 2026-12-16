"""S10 - Descriptive archetypes of the 61 reference DBSCAN outliers (RQ3) and
the share of sample activity they account for.

Archetype rules are descriptive cut-offs used only to summarise the outliers
(they play no part in detection):
  high volume     : total_sent_eth > 100 ETH
  high gas bid    : avg_gas_price_gwei >= 20 Gwei   (sample median 0.79 Gwei)
  high frequency  : tx_count >= 100
"""
import pandas as pd
from common import RESULTS


def main():
    F = pd.read_csv(f"{RESULTS}/s02_entity_features.csv")
    L = pd.read_csv(f"{RESULTS}/s03_reference_labels.csv")
    F = F.merge(L, on="from_address")
    O = F[F.dbscan_label == -1].copy()
    hv = O.total_sent_eth > 100
    hg = O.avg_gas_price_gwei >= 20
    hf = O.tx_count >= 100
    O["archetype"] = "other"
    O.loc[hv & hf, "archetype"] = "high volume + high frequency"
    O.loc[hv & ~hf, "archetype"] = "high volume"
    O.loc[~hv & hg, "archetype"] = "high gas bid"
    O.loc[~hv & ~hg & hf, "archetype"] = "high frequency only"
    A = O.groupby("archetype").agg(n=("from_address", "size"),
                                   median_tx=("tx_count", "median"),
                                   median_total_eth=("total_sent_eth", "median"),
                                   median_gas_gwei=("avg_gas_price_gwei", "median"),
                                   both_windows=("active_days", lambda s: int((s == 2).sum()))).reset_index()
    A.to_csv(f"{RESULTS}/s10_outlier_archetypes.csv", index=False)
    clusters = F.groupby("dbscan_label").agg(n=("from_address", "size"),
                                             median_tx=("tx_count", "median"),
                                             median_total_eth=("total_sent_eth", "median"),
                                             share_active_both_windows=("active_days", lambda s: float((s == 2).mean())),
                                             median_gas_gwei=("avg_gas_price_gwei", "median")).reset_index()
    clusters.to_csv(f"{RESULTS}/s10_reference_clusters.csv", index=False)
    share = pd.Series(dict(outliers=len(O), share_of_entities=len(O) / len(F),
                           share_of_eth_sent=O.total_sent_eth.sum() / F.total_sent_eth.sum(),
                           share_of_tx=O.tx_count.sum() / F.tx_count.sum(),
                           eth_sent_outliers=O.total_sent_eth.sum(), eth_sent_all=F.total_sent_eth.sum(),
                           single_tx_outliers=int((O.tx_count == 1).sum()),
                           outliers_active_both_windows=int((O.active_days == 2).sum())))
    share.to_csv(f"{RESULTS}/s10_outlier_share.csv")
    O[["from_address", "archetype"]].to_csv(f"{RESULTS}/s10_outlier_archetype_labels.csv", index=False)
    print(A.to_string()); print(clusters.to_string()); print(share.to_string())


if __name__ == "__main__":
    main()
