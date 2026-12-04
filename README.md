# Equity crowdfunding as a pipeline to institutional capital

Advanced Data Analytics, HEC Lausanne, autumn 2026 — Arthur Pillet.

Do the financials and terms disclosed in a U.S. Regulation Crowdfunding (Reg CF)
offering predict (1) whether the issuer raises a Regulation D round (Form D) within
24 months after the campaign (main target) and (2) whether the campaign reaches its
target (secondary)?

## Repository layout

| Path | Step |
|---|---|
| `src/download.py` | Downloads every raw input into `data/raw/` (filters nothing) |
| `src/cf_data.py`, `src/formd_data.py` | Read the SEC quarterly zips |
| `src/targets.py` | Builds the success and Form D targets (C-U text parser, tested in `tests/test_targets.py`) |
| `src/edgar_history.py` | Reads the EDGAR `submissions` files (SIC coverage check, filings used for the broader institutional-capital target) |
| `src/survival.py` | Discrete-time duration model of the time from the deadline to the first Form D (event times with censoring, campaign-month data, hazard regression, concordance, Kaplan–Meier) |
| `tests/` | Unit tests (`pytest tests`): the C-U text parser on real progress-update texts, and the duration-model helpers on a toy example |
| `src/features.py` | Builds the explanatory variables (Form C terms and financials, issuer, platform, regulatory periods, lagged FRED series, constant dollars) |
| `src/explore.py` | Helpers for descriptive rates and plots |
| `src/models.py` | Time split, leakage-free preprocessing pipeline, model grids, time-ordered tuning, issuer-level bootstrap evaluation, permutation importance, k-means scan |
| `src/edgar_review.py` | Fetches the EDGAR filings of the 50 sampled offerings → `data/processed/edgar_evidence.txt`, for a blind review of the success target |
| `notebooks/00_feasibility.ipynb` | Checks the data can support the research question; sample funnel; validation and systematic audit of the success target |
| `notebooks/02_clean.ipynb` | Builds the offering table → `data/processed/offerings.parquet` |
| `notebooks/03_features.ipynb` | Builds the explanatory variables → `data/processed/features.parquet` |
| `notebooks/04_explore.ipynb` | Descriptive statistics, missing values, distributions, Form D and success rates by year/platform/security, correlations |
| `notebooks/05_models.ipynb` | Logistic regression, decision tree, random forest, gradient boosting, k-nearest neighbours and neural network for the Form D target (main) and success (secondary), trained on 2016–2021 and tested on 2022 onwards; robustness checks and calibration; a duration model of the time to the first Form D; PCA, k-means and a Gaussian mixture on financial ratios. Saves metrics, robustness, test predictions, importances, coefficients and clusters as CSV in `data/processed/` |
| `notebooks/06_extended.ipynb` | Pre-registered extension (`reports/preregistration.md`): new variable groups judged in cross-validation, one test evaluation, three new targets (Form D ≥ \$1M, Form D found by name, institutional capital beyond Form D), amounts raised |
| `data/processed/` | Derived files: `*.parquet` are rebuilt, not committed; `model_*.csv`, `pca_*.csv`, `kmeans_scan.csv`, `cluster_*.csv`, `gmm_*.csv`, `survival_*.csv`, `extended_*.csv` are the model results read by the figures notebook; `manual_check_sample.csv` (50 sampled offerings), `edgar_evidence.txt` and `llm_review.csv` (blind review, see below) and `manual_check_100.csv` (human check, filled by hand) are committed |
| `reports/llm_review_prompt.md` | Prompt and settings of the blind LLM review (sample of 50) |
| `reports/llm_review_100_prompt.md` | Steps and prompt of the second blind LLM review, on the proportional sample of 100 also checked by hand |
| `reports/preregistration.md` | Variables, targets and decision rules of the extension, committed before they were computed |
| `paper/` | Paper (SIAM style) |

## Reproduce

```bash
pip install -r requirements.txt
export SEC_UA="Your Name your.email@example.com"   # the SEC requires a contact in every request
python -m src.download          # ~210 MB of SEC and FRED files + ~9,000 EDGAR submissions files, ~25 min
```

`SEC_UA` is your own name and email: the SEC asks every user of its data to identify themselves.

There is no `01` notebook: obtaining the data is the `src/download.py` module above, so that it runs
from a terminal without Jupyter. Then run the notebooks in order, each top to bottom in a fresh kernel,
and the parser tests with `pytest tests`.


| Notebook | Runtime | Memory |
|---|---|---|
| `00_feasibility` | ~1–2 min | < 4 GB |
| `02_clean` | ~1–2 min | < 4 GB |
| `03_features` | < 1 min | < 4 GB |
| `04_explore` | < 1 min | < 2 GB |
| `05_models` | ~5–7 min (uses all CPU cores; reads the Form D zips once) | < 4 GB |
| `06_extended` | ~5–10 min (reads the Form D zips and the EDGAR submissions files) | < 4 GB |

Times measured on a laptop (Apple Silicon); Nuvolos may be slower.

`requirements.txt` pins the versions installed on Nuvolos (Python 3.12, scikit-learn 1.8). The committed
results were produced on a laptop with Python 3.9 and scikit-learn 1.6.1; re-running on Nuvolos can move
model scores slightly (tree ensembles and the neural network depend on library internals).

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
- **EDGAR submissions files** (filing history of each issuer) — <https://data.sec.gov/submissions/>. Public domain.
- **FRED** (Federal Reserve Bank of St. Louis) — CPIAUCSL, FEDFUNDS, BABATOTALSAUS (public domain); NASDAQCOM (© Nasdaq), UMCSENT (© University of Michigan), VIXCLS (© Cboe). Copyrighted series are downloaded for private use only and never committed.

SEC requests carry a declared User-Agent and stay under 10 requests per second, as the SEC requires.
