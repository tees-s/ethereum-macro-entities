# Macro-entities on the Ethereum blockchain

Code, data and results for the manuscript

> T. Saengsri and W. Jaidee, "Characterizing Macro-Entities on the Ethereum Blockchain: Behavioral Anomaly Detection via Unsupervised Density and Tree-based Mining," manuscript under review.

The analysis aggregates 100,000 Ethereum transactions into six behavioral features for each of the 49,691 sending addresses. It flags extreme senders with DBSCAN, choosing ε with the Kneedle method, and compares the result with Isolation Forest, LOF, HDBSCAN, One-Class SVM, an autoencoder and a one-dimensional volume threshold. Every number in the manuscript is read from the files in `results/`, and every file there is produced by one of the scripts in `code/`.

## Repository layout

| Path | Content |
|---|---|
| `data/eth_transactions_2025Q3_100k.csv` | The transaction sample (100,000 rows) |
| `data/tx_hashes.txt` | The 100,000 transaction hashes, one per line |
| `code/` | Analysis scripts `s01` … `s11` and the shared helpers in `common.py` |
| `results/` | All result tables (CSV/JSON) and figures; `results/SUMMARY.md` collects them in one page |
| `results/s02_entity_features.csv` | The derived sender-level feature matrix |

## Data

Source: Google BigQuery public table `bigquery-public-data.crypto_ethereum.transactions`, which is produced by the open-source [Ethereum ETL](https://github.com/blockchain-etl/ethereum-etl) software. The file was downloaded as a CSV from the table's [Kaggle listing](https://www.kaggle.com/datasets/bigquery/ethereum-blockchain) on 25 July 2025, limited to 100,000 rows. No query or sampling rule is available for this download, so the sample is documented by its content instead.

| Window | Date (UTC) | Time span (UTC) | Blocks | Transactions | Senders |
|---|---|---|---|---|---|
| W1 | 16 Apr 2025 | 00:00:11–23:59:23 | 22,277,826–22,284,993 | 33,141 | 19,495 |
| W2 | 25 Jul 2025 | 07:23:35–08:49:11 | 22,994,651–22,995,075 | 66,859 | 31,296 |

About 2.8% of the on-chain transactions in the W1 block span and 66% of those in W2 are in the sample (`s01`). 1,100 senders appear in both windows. 300 randomly drawn transactions were checked against a public Ethereum JSON-RPC node, and all fields matched (`results/s01_verification_sample.csv`).

Columns of the CSV:

| Column | Meaning |
|---|---|
| `hash` | Transaction hash |
| `block_timestamp` | Block time, UTC |
| `from_address` | Sender |
| `to_address` | Receiver; empty for the 63 contract creations |
| `value` | Transferred value in wei |
| `gas` | Gas limit |
| `gas_price` | Gas price in wei |

To re-extract the sample, select these columns from the BigQuery table for the hashes in `data/tx_hashes.txt`, restricting `block_timestamp` to the two dates above.

## Running the analysis

Tested with Python 3.12.4 on Windows, on a 4-core machine with 8 GB of memory.

```
pip install -r requirements.txt
cd code
python s01_data_integrity.py
...
```

Run the scripts in the order below, because later scripts read the outputs of earlier ones. `s01` and `s06` query a public Ethereum node and need internet access. `s06c` needs the recording sheet made by `s06b`, filled in by hand (see [Etherscan labels](#etherscan-labels)). `s03`, `s03b` and `s04d` are the slowest steps. DBSCAN on all senders is computed exactly with a memory-light method (`common.DBSCANFromTree`): it cuts the single-linkage tree of the mutual-reachability graph at ε and attaches border points to their nearest core point. A standard implementation would need about 19 GB for the ε-neighborhoods. `s03` checks the method against scikit-learn's DBSCAN on random subsets, and the labels are identical (`results/s03_validation_vs_sklearn.csv`).

| Order | Script | What it produces | Used in the manuscript |
|---|---|---|---|
| 1 | `s01_data_integrity.py` | Integrity checks, RPC verification, block ranges, coverage | TABLE I, Sec. II-A |
| 2 | `s02_descriptives_vif.py` | Sender features, descriptive statistics, VIF, Spearman correlations | TABLE III, Fig. 2 |
| 3 | `s03_dbscan.py` | Kneedle ε for each min_samples, (min_samples, ε) grid, reference labels, validation | TABLE IV, Figs. 3–4 |
| 4 | `s03b_minsamples_stability.py` | Stability of the noise set on random halves of the senders | TABLE IV |
| 5 | `s03c_neighbour_count.py` | Size of the ε-neighborhoods at the reference setting | Sec. II-D |
| 6 | `s03d_ms_core.py` | Overlap of the noise sets across min_samples | Sec. III-B |
| 7 | `s04_baselines.py` | Alternative detectors, agreement, McNemar test, Isolation Forest sensitivity | TABLES II and VI, Sec. III-D |
| 8 | `s04b_baseline_sensitivity.py` | LOF and HDBSCAN parameter sensitivity | Sec. III-D |
| 9 | `s04c_lof_dedup.py` | LOF after removing duplicate feature vectors | Sec. III-D |
| 10 | `s04d_partition_quality.py` | Silhouette, DBI and CH of each method's flagged/unflagged split | TABLE VI |
| 11 | `s05_stability.py` | Transformations, ablation, subsampling, temporal stability | TABLE VII, Sec. III-E |
| 12 | `s05b_graph_features.py` | Degree and PageRank features | TABLE VII |
| 13 | `s06_entity_sheet.py` | On-chain check of the flagged senders (account type, nonce, Etherscan link) | Sec. II-E, III-F |
| 14 | `s06b_annotator_files.py` | Recording sheet for the Etherscan labels of the 61 DBSCAN outliers (`annotation/`, not in the repository) | Sec. II-E |
| 15 | `s07_dbcv.py` | DBCV of the reference partition | Sec. III-B |
| 16 | `s08_profiles_figures.py` | Outliers vs. other senders | TABLE V |
| 17 | `s10_archetypes.py` | Descriptive archetypes of the outliers | Sec. III-C, TABLE VIII |
| 18 | `s06c_label_categories.py` | Categories of the 61 DBSCAN outliers from the recorded labels (fixed rule) | Sec. III-F, TABLE VIII |
| 19 | `s05c_gasnorm_archetypes.py` | Archetypes kept under hourly gas-price normalization | Sec. III-E |
| 20 | `s11_paper_figures.py` | Figures 1–5 | Figs. 1–5 |
| 21 | `s09_summary.py` | `results/SUMMARY.md` | – |

`results/s03_knn_distances.npy` is not stored in the repository because `s03` regenerates it; `s11` needs it for Fig. 3.

## Etherscan labels

`results/s06_entity_verification_sheet.csv` holds the on-chain check of the 115 senders flagged by DBSCAN or Isolation Forest: account type (eth_getCode), nonce and Etherscan link, read on 16 December 2026 (UTC).

For the 61 DBSCAN outliers, one author opened each Etherscan address page on 17 December 2026 and copied the public name tag and the label chips shown into the sheet made by `s06b` (its instructions are in Thai). ENS names and Etherscan's EIP-7702 delegation indicator were kept as notes and are not counted as labels. `s06c` then assigns each outlier to one of five categories (centralized exchange; DeFi protocol or router; market maker or trading firm; other labeled service; unlabeled) with a keyword rule that was written before the recording and is given in the script. Because the categories follow mechanically from the copied text, there was one recorder and no inter-annotator agreement is computed.

`results/s06_label_categories.csv` gives the address, Etherscan link, archetype and category of every outlier, and `results/s06_label_summary.json` the counts. Etherscan's terms of service do not allow its name tags to be redistributed, so the filled-in sheet is not part of the repository; the tags can be viewed through the links. Etherscan labels can change over time, and they are not ground truth for legitimate or illicit behavior.

## Notes on comments in the code

Some comments refer to the review of the manuscript. "Reviewer A" and "Reviewer B" mark the review comment a script responds to. "v5" means the previous version of the manuscript. `s03` reproduces that version's setting, which used only the first 10,000 senders (`results/s03_original_first10k_reproduction.csv`), and `s04` keeps its >100 ETH grouping rule for comparison. Both are reported so that the corrections made in the current version can be checked.

## License

Code: MIT License (see `LICENSE`). Results and derived data (`results/`, `data/tx_hashes.txt`): CC BY 4.0. The transaction extract in `data/` is public Ethereum mainnet data obtained from the BigQuery public dataset `bigquery-public-data.crypto_ethereum`. It is redistributed here for reproducibility, and its use remains subject to the terms of that source.
