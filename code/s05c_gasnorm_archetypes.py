"""S05c - Which outlier archetypes survive when gas price is normalized by the
hourly median gas price (Reviewer A: gas price as a network-dependent signal).

Re-runs the 'gas normalised by hourly median' configuration of s05 (min_samples = 5,
Kneedle eps re-derived) and cross-tabulates the result with the s10 archetypes of the
61 reference outliers.
"""
import pandas as pd
from common import load_transactions, build_features, FEATURES, RESULTS
from s05_stability import run


def main():
    tx = load_transactions()
    F = build_features(tx, extras=True)
    tx["hour"] = tx.block_timestamp.dt.floor("h")
    tx["gas_rel"] = tx.gas_price_gwei / tx.groupby("hour").gas_price_gwei.transform("median")
    F["avg_gas_rel_hour"] = tx.groupby("from_address").gas_rel.mean().reindex(F.from_address).values
    cols = [c if c != "avg_gas_price_gwei" else "avg_gas_rel_hour" for c in FEATURES]
    noise, eps = run(F, cols)
    flag = pd.Series(noise, index=F.from_address)

    arch = pd.read_csv(f"{RESULTS}/s10_outlier_archetype_labels.csv").set_index("from_address").archetype
    a = arch.to_frame().assign(kept=flag.reindex(arch.index).values.astype(bool))
    out = a.groupby("archetype").kept.agg(n="count", kept="sum").reset_index()
    out["share_kept"] = out.kept / out.n
    out.loc[len(out)] = ["all reference outliers", int(out.n.sum()), int(out.kept.sum()), out.kept.sum() / out.n.sum()]
    out["eps"] = eps
    out["n_flagged_config"] = int(noise.sum())
    out.to_csv(f"{RESULTS}/s05c_gasnorm_archetypes.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
