"""Assign a category to each DBSCAN outlier from what Etherscan shows (fixed rule, no judgement).

Input : annotation/s06_etherscan_61.xlsx, filled by one author: name tag and label chips copied verbatim.
Output: results/s06_label_categories.csv  (address, archetype, category, matched keyword; no name tags,
        because Etherscan's terms of service do not allow name tags to be redistributed)
        results/s06_label_summary.json   (counts per category, overall and per archetype)
        ../annotation/s06_label_review.csv (local only: name tag, chips and the rule that fired, for checking)

The rule was written before any row was filled in. It is applied to the label chips and name tag
together, case-insensitively, and the first matching rule wins:
  1. no name tag and no chips                                  -> unlabeled
  2. a chip or tag contains "decentralized exchange"          -> DeFi protocol or router
  3. a chip or tag contains "exchange"                        -> centralized exchange
  4. a chip or tag contains a DeFi keyword (DEX, DeFi, router, aggregator, swap, lending, liquidity pool,
     protocol)                                                 -> DeFi protocol or router
  5. a chip or tag contains "market maker", "trading" or "OTC" -> market maker or trading firm
  6. anything else that is labeled                             -> other labeled service

ENS names (chosen by the account owner) and Etherscan's EIP-7702 delegation indicator (account state, already read
from the chain in s06) are kept in the notes column and are not counted as labels.

After recording, the "other labeled service" group is described by the label chips it carries (OTHER_CHIPS below,
chosen after seeing the data). This tally is descriptive only and changes no category.
"""
import os, re, json
import pandas as pd

from common import RESULTS as RES

HERE = os.path.dirname(os.path.abspath(__file__))
SHEET = os.path.join(HERE, "..", "annotation", "s06_etherscan_61.xlsx")
EMPTY = {"", "-", "–", "nan", "none", "no public label"}
RULES = [
    ("DeFi protocol or router", [r"decentrali[sz]ed exchange"]),
    ("centralized exchange", [r"exchange"]),
    ("DeFi protocol or router", [r"\bdex\b", r"defi", r"router", r"aggregator", r"swap", r"lending", r"liquidity pool",
                                 r"protocol"]),
    ("market maker or trading firm", [r"market maker", r"trading", r"\botc\b"]),
]
CATS = ["centralized exchange", "DeFi protocol or router", "market maker or trading firm", "other labeled service",
        "unlabeled"]
OTHER_CHIPS = ["Deposit Address", "MEV Builder", "Bridge", "Phish / Hack"]     # descriptive tally only (see above)
OTHER_REST = "other name tag or label"


def chip_group(chips):
    cs = {c.strip().lower() for c in chips.split(";") if c.strip()}
    return next((k for k in OTHER_CHIPS if k.lower() in cs), OTHER_REST)


def clean(v):
    s = "" if pd.isna(v) else str(v).strip()
    return "" if s.lower() in EMPTY else s


def categorize(tag, chips):
    text = f"{tag} ; {chips}".lower()
    if not tag and not chips:
        return "unlabeled", ""
    for cat, pats in RULES:
        for p in pats:
            if re.search(p, text):
                return cat, p
    return "other labeled service", ""


def main(sheet=SHEET, write=True):
    T = pd.read_excel(sheet, sheet_name="etherscan")
    filled = T.name_tag.notna() & T.name_tag.astype(str).str.strip().ne("")     # "-" counts as recorded
    G = pd.read_excel(sheet, sheet_name=0, header=None)
    drow = G[G[0].astype(str).str.startswith("วันที่บันทึก")]
    recorded_on = clean(drow.iloc[0, 1]) if len(drow) and G.shape[1] > 1 else ""
    if recorded_on and " 00:00:00" in recorded_on:
        recorded_on = recorded_on.replace(" 00:00:00", "")
    T["name_tag"] = T.name_tag.map(clean)
    T["label_chips"] = T.label_chips.map(clean)
    T[["category", "matched"]] = [categorize(a, b) for a, b in zip(T.name_tag, T.label_chips)]
    arch = pd.read_csv(os.path.join(RES, "s10_outlier_archetype_labels.csv"))
    acol = [c for c in arch.columns if c != "from_address"][0]
    T = T.merge(arch[["from_address", acol]].rename(columns={acol: "archetype"}), on="from_address", how="left")
    if not write:
        return T
    T[["row", "from_address", "etherscan_url", "archetype", "category", "matched"]].to_csv(
        os.path.join(RES, "s06_label_categories.csv"), index=False)
    T[["row", "from_address", "name_tag", "label_chips", "notes", "category", "matched"]].to_csv(
        os.path.join(HERE, "..", "annotation", "s06_label_review.csv"), index=False, encoding="utf-8-sig")
    counts = T.category.value_counts().reindex(CATS, fill_value=0)
    oth = T[T.category == "other labeled service"].label_chips.map(chip_group)
    chain = pd.read_csv(os.path.join(RES, "s06_entity_verification_sheet.csv"))
    on7702 = set(chain[chain.account_type_now.astype(str).str.contains("7702")].from_address) & set(T.from_address)
    shown = set(T[T.notes.astype(str).str.contains("Delegated to", case=False)].from_address)
    summ = dict(n_outliers=len(T), n_rows_filled=int(filled.sum()), recorded_on=recorded_on, n_labeled=int((T.category != "unlabeled").sum()),
                counts={k: int(v) for k, v in counts.items()},
                other_by_chip=oth.value_counts().reindex(OTHER_CHIPS + [OTHER_REST], fill_value=0).astype(int).to_dict(),
                eip7702=dict(on_chain=len(on7702), shown_by_etherscan=len(shown), same_accounts=on7702 == shown),
                by_archetype={a: g.category.value_counts().reindex(CATS, fill_value=0).astype(int).to_dict()
                              for a, g in T.groupby("archetype")})
    json.dump(summ, open(os.path.join(RES, "s06_label_summary.json"), "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
