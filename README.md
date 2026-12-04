# Equity crowdfunding as a pipeline to institutional capital

Advanced Data Analytics, HEC Lausanne, autumn 2026 — Arthur Pillet.

Do the financials and terms disclosed in a U.S. Regulation Crowdfunding (Reg CF)
offering predict (1) whether the campaign reaches its target and (2) whether the
issuer raises a Regulation D round (Form D) within 24 months?

## Repository layout

| Path | Step |
|---|---|
| `src/download.py` | Downloads every raw input into `data/raw/` (filters nothing) |
| `src/cf_data.py`, `src/formd_data.py` | Read the SEC quarterly zips |
| `src/targets.py` | Builds the success and Form D targets |
| `src/features.py` | Builds the explanatory variables (Form C terms and financials, issuer, platform, regulatory periods, lagged FRED series, constant dollars) |
| `src/explore.py` | Helpers for descriptive rates and plots |
| `src/models.py` | Time split, leakage-free preprocessing pipeline, model grids, time-ordered tuning, issuer-level bootstrap evaluation, permutation importance, k-means scan |
| `src/edgar_review.py` | Fetches the EDGAR filings of the 50 sampled offerings → `data/processed/edgar_evidence.txt`, for a blind review of the success target |
| `notebooks/00_feasibility.ipynb` | Checks the data can support the research question |
| `notebooks/02_clean.ipynb` | Builds the offering table → `data/processed/offerings.parquet` |
| `notebooks/03_features.ipynb` | Builds the explanatory variables → `data/processed/features.parquet` |
| `notebooks/04_explore.ipynb` | Descriptive statistics, missing values, distributions, Form D and success rates by year/platform/security, correlations |
| `notebooks/05_models.ipynb` | Logistic regression, decision tree, random forest, gradient boosting, k-nearest neighbours and neural network for the Form D target (main) and success (secondary), trained on 2016–2021 and tested on 2022 onwards; robustness checks and calibration; PCA + k-means on financial ratios. Saves metrics, robustness, test predictions, importances, coefficients and clusters as CSV in `data/processed/` |
| `data/processed/` | Derived files: `*.parquet` are rebuilt, not committed; `model_*.csv`, `pca_*.csv`, `kmeans_scan.csv`, `cluster_*.csv` are the model results read by the figures notebook; `manual_check_sample.csv` (50 sampled offerings), `edgar_evidence.txt` and `llm_review.csv` (blind review, see below) are committed |
| `reports/llm_review_prompt.md` | Prompt and settings of the blind LLM review |
| `paper/` | Paper (SIAM style) |

## Reproduce

```bash
pip install -r requirements.txt
python -m src.download          # ~210 MB, a few minutes
```

Then run the notebooks in order, each top to bottom in a fresh kernel.
| Notebook | Runtime | Memory |
|---|---|---|
| `00_feasibility` | ~1–2 min | < 4 GB |
| `02_clean` | ~1–2 min | < 4 GB |
| `03_features` | < 1 min | < 4 GB |
| `04_explore` | < 1 min | < 2 GB |
| `05_models` | ~3–5 min (uses all CPU cores; reads the Form D zips once) | < 4 GB |

Times measured on a laptop (Apple Silicon); Nuvolos may be slower.

### Validation of the success target (optional to re-run)

The last section of `00_feasibility` compares the parser with a blind review of the EDGAR filings of 50 sampled
offerings. Its inputs are committed, so the notebook needs no network. To fetch the evidence again
(~1 min, ~200 SEC requests; the SEC requires a User-Agent naming a contact):

```bash
SEC_UA="Your Name your.email@example.com" python -m src.edgar_review
```

The review itself (`data/processed/llm_review.csv`) was produced once by an LLM (Claude Sonnet) and is saved,
not regenerated; `reports/llm_review_prompt.md` states the prompt, model and date.

## Data and licences

Raw data are not committed (size, licences); `src/download.py` fetches them.

- **SEC Crowdfunding Offerings Data Sets**, 2016Q2 onwards — <https://www.sec.gov/dera/data/crowdfunding-offerings-data-sets>. Public domain.
- **SEC Form D Data Sets**, 2008 onwards — <https://www.sec.gov/dera/data/form-d>. Public domain.
- **FRED** (Federal Reserve Bank of St. Louis) — CPIAUCSL, FEDFUNDS, BABATOTALSAUS (public domain); NASDAQCOM (© Nasdaq), UMCSENT (© University of Michigan), VIXCLS (© Cboe). Copyrighted series are downloaded for private use only and never committed.

SEC requests carry a declared User-Agent and stay under 10 requests per second, as the SEC requires.
