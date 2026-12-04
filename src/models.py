"""Predictive models and clustering (notebooks/05_models.ipynb).

Everything a model sees is fitted on the training campaigns only: imputation,
scaling and one-hot encoding live inside a scikit-learn ``Pipeline``, so cross-
validation and the test set never leak into them. Training and test sets are
split by the date of the initial Form C (older campaigns train, recent ones test).

Main entry points: :func:`fit_models`, :func:`evaluate`, :func:`permutation_table`,
:func:`logit_coefficients`, :func:`kmeans_scan`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, silhouette_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import CATEGORICAL_FEATURES, MODEL_NUMERIC_FEATURES, REFERENCE_END

SEED = 0
# Train on campaigns whose initial Form C was filed before this date, test on the rest.
# The same date fixes the category levels in src.features (REFERENCE_END).
SPLIT_DATE = REFERENCE_END
CV_SPLITS = 4        # expanding-window folds inside the training period
CV_SCORING = "roc_auc"
N_BOOT = 1000        # bootstrap resamples of the test set

# Known only after launch (or targets / sample flags): never a model input.
POST_LAUNCH = ["Y_FORMD", "Y_SUCCESS", "Y_SOURCE", "FD_DURING", "AR_AFTER", "N_CU",
               "AMOUNT_RAISED", "WITHDRAWN", "DEADLINE", "TARGET", "FD_WINDOW_COMPLETE"]

# Financial profile of the issuer, used for PCA + k-means.
FIN_RATIOS = ["LOG_REVENUE", "REVENUE_GROWTH", "LOG_ASSETS", "SLOG_NET_INCOME", "NET_MARGIN",
              "DEBT_TO_ASSETS", "CASH_TO_ASSETS", "LOG_EMPLOYEES", "AGE_YEARS"]


def check_no_leak(num: list[str] = MODEL_NUMERIC_FEATURES, cat: list[str] = CATEGORICAL_FEATURES) -> None:
    """Fail loudly if a post-launch column slipped into the model inputs."""
    bad = set(num + cat) & set(POST_LAUNCH)
    if bad:
        raise ValueError(f"Post-launch columns among the features: {sorted(bad)}")


def temporal_split(df: pd.DataFrame, date_col: str = "C_DATE",
                   cutoff: pd.Timestamp = SPLIT_DATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test), each sorted by date: train before ``cutoff``, test on or after it.

    Sorting matters: ``TimeSeriesSplit`` assumes rows are in time order.
    """
    df = df.sort_values(date_col, kind="stable")
    return df[df[date_col] < cutoff], df[df[date_col] >= cutoff]


def label_known_before(df: pd.DataFrame, cutoff: pd.Timestamp = SPLIT_DATE,
                       months: int = 24) -> pd.Series:
    """True for campaigns whose Form D window (deadline + ``months``) closed before ``cutoff``.

    With the main split, late training campaigns have labels observed only after the
    test period starts. Training on these rows only mimics a model built on the
    cutoff date with the labels known then (a stricter, smaller training set).
    """
    end = df.DEADLINE.fillna(df.C_DATE + pd.Timedelta(days=120)) + pd.DateOffset(months=months)
    return end < cutoff


def make_preprocessor(num: list[str] = MODEL_NUMERIC_FEATURES,
                      cat: list[str] = CATEGORICAL_FEATURES) -> ColumnTransformer:
    """Median imputation + missing-value indicators + scaling for numbers; one-hot for categories.

    Fitted inside each training fold, never on validation or test rows.
    """
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", numeric, num), ("cat", categorical, cat)])


def model_specs(seed: int = SEED) -> dict[str, tuple[object, dict]]:
    """Model name -> (estimator, small hyper-parameter grid).

    ``class_weight="balanced"`` gives the rare class the same total weight as the
    frequent one. ``MLPClassifier`` and ``KNeighborsClassifier`` have no such option;
    ranking metrics (ROC-AUC, average precision) do not need it. The network does not
    use its built-in early stopping, which monitors accuracy on a held-out slice: with
    8 % positives it stops as soon as it predicts "no Form D" for everyone. It trains
    until the training loss stops improving (at most 2,000 epochs), and its grid
    contains strong L2 penalties (``alpha``) to prevent over-fitting instead.

    Grids were widened after a first run so that the chosen values sit inside them.
    A choice still on an edge is reported in 05_models rather than chased further:
    the strongest penalty winning for the success target means the inputs carry
    little signal there, which is itself a result.
    kNN uses Euclidean distance on standardised and one-hot inputs, which suits mixed
    tabular data poorly; it is kept as a course method and a weak reference. Its
    ``n_neighbors`` stops at 500, about half the smallest training fold (989 rows
    for the Form D target); it is not used in the smaller robustness samples.
    """
    return {
        "Logistic": (LogisticRegression(class_weight="balanced", max_iter=5000),
                     {"C": [0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}),
        "Decision tree": (DecisionTreeClassifier(class_weight="balanced", random_state=seed),
                          {"max_depth": [2, 3, 5, 8, 12], "min_samples_leaf": [20, 100, 300]}),
        "Random forest": (RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", n_jobs=1, random_state=seed),
            {"max_depth": [5, 10, None], "min_samples_leaf": [2, 5, 20, 50, 100]}),
        "Gradient boosting": (HistGradientBoostingClassifier(
            class_weight="balanced", max_iter=200, early_stopping=False, random_state=seed),
            {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [2, 4, 7, 31, 63], "min_samples_leaf": [50]}),
        "kNN": (KNeighborsClassifier(),
                {"n_neighbors": [25, 100, 300, 500], "weights": ["uniform", "distance"]}),
        "Neural network": (MLPClassifier(max_iter=2000, random_state=seed),
                           {"hidden_layer_sizes": [(16,), (32, 16)],
                            "alpha": [0.3, 1.0, 10.0, 30.0, 100.0]}),
    }


def fit_models(train: pd.DataFrame, target: str, num: list[str] = MODEL_NUMERIC_FEATURES,
               cat: list[str] = CATEGORICAL_FEATURES, seed: int = SEED,
               n_splits: int = CV_SPLITS, names: list[str] | None = None,
               ) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """Tune every model by time-ordered cross-validation on ``train``, refit the best on all of it.

    ``names`` restricts the run to some models of :func:`model_specs` (robustness checks).
    Returns the fitted pipelines and a table of cross-validated scores for every grid point.
    """
    check_no_leak(num, cat)
    X, y = train[num + cat], train[target].astype(int)
    cv = TimeSeriesSplit(n_splits=n_splits)
    fitted, rows = {}, []
    for name, (est, grid) in model_specs(seed).items():
        if names is not None and name not in names:
            continue
        pipe = Pipeline([("prep", make_preprocessor(num, cat)), ("model", clone(est))])
        search = GridSearchCV(pipe, {f"model__{k}": v for k, v in grid.items()},
                              scoring=CV_SCORING, cv=cv, n_jobs=-1, refit=True)
        search.fit(X, y)
        fitted[name] = search.best_estimator_
        res = pd.DataFrame(search.cv_results_)
        for _, r in res.iterrows():
            rows.append({"model": name,
                         "params": str({k.removeprefix("model__"): v for k, v in r.params.items()}),
                         "cv_mean": r.mean_test_score, "cv_std": r.std_test_score,
                         "best": r.rank_test_score == 1})
    return fitted, pd.DataFrame(rows)


def predict_scores(models: dict[str, Pipeline], X: pd.DataFrame) -> pd.DataFrame:
    """Predicted probability of the positive class, one column per model."""
    return pd.DataFrame({n: m.predict_proba(X)[:, 1] for n, m in models.items()}, index=X.index)


def top_share(y: np.ndarray, s: np.ndarray, q: float = 0.10) -> float:
    """Share of positives among the ``q`` highest-scored campaigns (precision at the top)."""
    k = max(1, int(round(q * len(s))))
    return float(np.asarray(y)[np.argsort(-np.asarray(s), kind="stable")[:k]].mean())


METRICS = {"ROC-AUC": roc_auc_score, "PR-AUC": average_precision_score, "Top-10% rate": top_share}


def evaluate(y: pd.Series, scores: pd.DataFrame, groups: pd.Series | None = None,
             reference: str = "Logistic", n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Test-set metrics with 95 % percentile bootstrap intervals.

    With ``groups`` (the issuer CIK), whole issuers are resampled rather than single
    campaigns: campaigns of one issuer are not independent, and resampling them
    together keeps the intervals honest. The same resamples are used for every model,
    so the difference with ``reference`` (columns ``diff_*``) is a paired comparison.
    """
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = [rng.integers(0, len(y), size=len(y)) for _ in range(n_boot)]
    else:
        codes = pd.factorize(pd.Series(groups).fillna("missing"))[0]
        members = pd.Series(np.arange(len(y))).groupby(codes).apply(np.array).to_list()
        idx = [np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
               for _ in range(n_boot)]
    rows = []
    for metric, f in METRICS.items():
        point = {m: f(y, scores[m].to_numpy()) for m in scores}
        boot = {m: np.array([f(y[i], scores[m].to_numpy()[i]) for i in idx]) for m in scores}
        for m in scores:
            d = boot[m] - boot[reference] if reference in boot else np.full(n_boot, np.nan)
            rows.append({"model": m, "metric": metric, "value": point[m],
                         "low": np.percentile(boot[m], 2.5), "high": np.percentile(boot[m], 97.5),
                         "diff_vs_ref": point[m] - point.get(reference, np.nan),
                         "diff_low": np.percentile(d, 2.5), "diff_high": np.percentile(d, 97.5)})
    out = pd.DataFrame(rows)
    out.loc[out.model == reference, ["diff_vs_ref", "diff_low", "diff_high"]] = np.nan
    return out


def permutation_table(models: dict[str, Pipeline], X: pd.DataFrame, y: pd.Series,
                      n_repeats: int = 10, seed: int = SEED) -> pd.DataFrame:
    """Drop in test ROC-AUC when one input column is shuffled (a category is shuffled as a whole)."""
    rows = []
    for name, m in models.items():
        r = permutation_importance(m, X, y.astype(int), scoring="roc_auc", n_repeats=n_repeats,
                                   random_state=seed, n_jobs=-1)
        rows.append(pd.DataFrame({"model": name, "feature": X.columns,
                                  "importance": r.importances_mean, "std": r.importances_std}))
    return pd.concat(rows, ignore_index=True)


def logit_coefficients(pipe: Pipeline) -> pd.DataFrame:
    """Coefficients of the fitted logistic regression, on standardised inputs.

    A numeric coefficient is the change in log-odds for a one-standard-deviation
    increase; a category's coefficient is relative to the average category
    (one-hot without a dropped level, with L2 penalty).
    """
    names = pipe.named_steps["prep"].get_feature_names_out()
    coef = pipe.named_steps["model"].coef_.ravel()
    out = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names], "coef": coef})
    out["odds_ratio"] = np.exp(out.coef)
    return out.sort_values("coef", key=abs, ascending=False, ignore_index=True)


def kmeans_scan(Z: np.ndarray, ks: range = range(2, 9), seed: int = SEED,
                sample: int = 4000) -> pd.DataFrame:
    """Inertia (for the elbow) and silhouette for each number of clusters k.

    The silhouette needs all pairwise distances, so it is computed on a fixed
    random sample of ``sample`` campaigns.
    """
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        sil = silhouette_score(Z, km.labels_, sample_size=min(sample, len(Z)), random_state=seed)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows)
