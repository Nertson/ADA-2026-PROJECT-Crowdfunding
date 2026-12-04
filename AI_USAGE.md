# AI usage log

Used to write the paper's appendix (tool declaration). One line per task.

| Date | Tool | Task | Files |
|---|---|---|---|
| 2026-10-24 | Claude Code (Claude Opus 5.5) | Repo skeleton, `src/download.py`, `src/cf_data.py`, feasibility checks script | `.gitignore`, `requirements.txt`, `src/`, `reports/feasibility.md` |
| 2026-10-24 | Claude Code (Claude Opus 5.5) | C-U text parser and target construction (`src/targets.py`), Form D reader, feasibility notebook, README, proposal draft | `src/targets.py`, `src/formd_data.py`, `notebooks/00_feasibility.ipynb`, `README.md`, `reports/proposal_draft.md` |
| 2026-10-28 | Claude Code (Claude Opus 5.5) | Fix readers for quarters missing a table, plausibility flags on targets/deadlines, `02_clean` notebook persisting the offering table, protect the manual-check file | `src/cf_data.py`, `src/formd_data.py`, `src/targets.py`, `notebooks/02_clean.ipynb`, `notebooks/00_feasibility.ipynb` |
| 2026-10-28 | Claude Code (Claude Opus 5.5) | Notebooks locate the repo root robustly (ModuleNotFoundError on src) | `notebooks/00_feasibility.ipynb`, `notebooks/02_clean.ipynb` |
| 2026-11-02 | Claude Code (Claude Opus 5.5) | Sample-construction funnel and reasons for unclassified campaigns; check of data-set completeness against the EDGAR form index | `notebooks/00_feasibility.ipynb` |
| 2026-12-04 | Claude Code (Claude Opus 5.5) | Explanatory variables (financial ratios, issuer, platform, security type, regulatory periods, lagged FRED series, CPI deflation), check of the regulatory dates in the data, exploratory notebook | `src/features.py`, `src/explore.py`, `notebooks/03_features.ipynb`, `notebooks/04_explore.ipynb`, `README.md` |
| 2026-12-04 | Claude Code (Claude Opus 5.5; review by a Claude Sonnet subagent) | Blind validation of the success target: EDGAR fetch script, LLM review of 50 sampled offerings from the fetched filings only, comparison section | `src/edgar_review.py`, `data/processed/edgar_evidence.txt`, `data/processed/llm_review.csv`, `reports/llm_review_prompt.md`, `notebooks/00_feasibility.ipynb`, `README.md` |
| 2026-12-04 | Claude Code (Claude Opus 5.5) | Modelling step: time split, leakage-free pipelines, tuning by time-ordered cross-validation, logistic/tree/gradient boosting/neural network for both targets, bootstrap evaluation, permutation importance, PCA + k-means, robustness checks, results summary | `src/models.py`, `notebooks/05_models.ipynb`, `data/processed/model_*.csv`, `data/processed/pca_*.csv`, `data/processed/kmeans_scan.csv`, `data/processed/cluster_*.csv`, `README.md` |
