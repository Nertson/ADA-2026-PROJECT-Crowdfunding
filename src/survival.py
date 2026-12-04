"""Discrete-time duration model for the time from the campaign deadline to the first Form D.

The 24-month classification target drops every campaign whose window is not yet
fully observed (right-censoring handled by exclusion). A duration model keeps them:
each campaign contributes one row per month after its deadline, until its first
Form D (event) or until the data end (censored). A logistic regression on these
campaign-months estimates the monthly hazard of a first Form D,

    h(t | x) = P(first Form D in month t | none before, x),

and the probability of a Form D within m months is 1 - prod_{t<=m} (1 - h(t | x)).

Censoring at a chosen date also gives a model that only uses what was known on
that date: training months after the split date are simply not observed.

Main entry points: :func:`event_times`, :func:`person_months`, :func:`fit_hazard`,
:func:`cumulative_probability`, :func:`concordance`, :func:`kaplan_meier`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models import make_preprocessor

MAX_MONTHS = 36
# Baseline hazard: one level per band of months after the deadline.
PERIOD_BANDS = [(1, 3), (4, 6), (7, 12), (13, 24), (25, 36)]


def _band(t: np.ndarray) -> np.ndarray:
    out = np.empty(len(t), dtype=object)
    for lo, hi in PERIOD_BANDS:
        out[(t >= lo) & (t <= hi)] = f"{lo:02d}-{hi:02d}"
    return out


def _months_until(start: pd.Series, date: pd.Series) -> pd.Series:
    """Smallest t with date <= start + t months (calendar months, as pd.DateOffset)."""
    t = (date.dt.year - start.dt.year) * 12 + (date.dt.month - start.dt.month)
    return t + (date.dt.day > start.dt.day).astype(int)


def _months_within(start: pd.Series, end: pd.Timestamp) -> pd.Series:
    """Largest t with start + t months <= end."""
    t = (end.year - start.dt.year) * 12 + (end.month - start.dt.month)
    return t - (end.day < start.dt.day).astype(int)


def event_times(off: pd.DataFrame, formd: pd.DataFrame, data_end: pd.Timestamp | None = None,
                max_months: int = MAX_MONTHS) -> pd.DataFrame:
    """Months from the deadline to the first new Form D (type D) by the same CIK, per campaign.

    Returns ``T`` (last month observed: the event month, or the censoring month) and
    ``E`` (1 if a Form D was observed in month ``T``). Follow-up stops at ``data_end``
    (default: the last Form D filing in the data, as for ``FD_WINDOW_COMPLETE``) and at ``max_months``. Campaigns with no
    observed month after the deadline (or no CIK) get ``T = 0`` and should be dropped.
    The deadline is the one used for ``Y_FORMD`` (Form C date + 120 days if missing),
    so that ``E = 1`` and ``T <= 24`` reproduce ``Y_FORMD`` on complete windows.
    """
    fd = formd[formd.SUBMISSIONTYPE == "D"][["CIK", "DATE"]]
    data_end = formd.DATE.max() if data_end is None else data_end
    end = off.DEADLINE.fillna(off.C_DATE + pd.Timedelta(days=120))
    m = pd.DataFrame({"FILE_NUMBER": off.index, "CIK": off.CIK.values, "END": end.values}).merge(fd, on="CIK")
    first = m[m.DATE > m.END].groupby("FILE_NUMBER").DATE.min().reindex(off.index)
    to_event = _months_until(end, first)
    observed = _months_within(end, data_end).clip(lower=0, upper=max_months)
    observed[off.CIK.isna()] = 0
    hit = to_event.notna() & (to_event <= observed)
    return pd.DataFrame({"T": np.where(hit, to_event, observed).astype(int), "E": hit.astype(int)},
                        index=off.index)


def person_months(df: pd.DataFrame, times: pd.DataFrame) -> pd.DataFrame:
    """One row per campaign and observed month (t = 1..T), with ``EVENT`` = 1 in the event month."""
    keep = times[times["T"] > 0]
    rep = np.repeat(keep.index.to_numpy(), keep["T"].to_numpy())
    t = np.concatenate([np.arange(1, n + 1) for n in keep["T"].to_numpy()])
    out = df.loc[rep].copy()
    out["MONTH"] = t
    out["PERIOD"] = _band(t)
    last = np.repeat(keep["T"].to_numpy(), keep["T"].to_numpy())
    out["EVENT"] = ((t == last) & np.repeat(keep["E"].to_numpy(), keep["T"].to_numpy()).astype(bool)).astype(int)
    return out


def fit_hazard(pm: pd.DataFrame, num: list[str], cat: list[str], C: float) -> Pipeline:
    """Logistic regression of the monthly event indicator on the inputs and the month band.

    No class weights: the hazard is meant to be a real probability, so that the
    cumulative probabilities can be compared with observed rates.
    """
    pipe = Pipeline([("prep", make_preprocessor(num, cat + ["PERIOD"])),
                     ("model", LogisticRegression(C=C, max_iter=5000))])
    return pipe.fit(pm[num + cat + ["PERIOD"]], pm.EVENT)


def cumulative_probability(pipe: Pipeline, df: pd.DataFrame, num: list[str], cat: list[str],
                           months: int = 24) -> pd.Series:
    """P(first Form D within ``months`` after the deadline) = 1 - prod (1 - h(t)), per campaign."""
    surv = pd.Series(1.0, index=df.index)
    X = df[num + cat].copy()
    for t in range(1, months + 1):
        X["PERIOD"] = _band(np.array([t]))[0]
        surv *= 1 - pipe.predict_proba(X)[:, 1]
    return 1 - surv


def concordance(T: np.ndarray, E: np.ndarray, risk: np.ndarray) -> float:
    """Harrell's C: among comparable pairs (i had the event before j's time), share with risk_i > risk_j.

    Ties in risk count one half. 0.5 = no ranking ability, 1 = perfect.
    """
    T, E, risk = map(np.asarray, (T, E, risk))
    num = den = 0.0
    for i in np.flatnonzero(E == 1):
        later = T > T[i]
        den += later.sum()
        num += (risk[i] > risk[later]).sum() + 0.5 * (risk[i] == risk[later]).sum()
    return num / den


def kaplan_meier(T: pd.Series, E: pd.Series, max_months: int = MAX_MONTHS) -> pd.Series:
    """Cumulative share with a Form D by month t, 1 - S(t), from the Kaplan-Meier estimator."""
    surv, out = 1.0, {}
    for t in range(1, max_months + 1):
        at_risk = (T >= t).sum()
        events = ((T == t) & (E == 1)).sum()
        if at_risk:
            surv *= 1 - events / at_risk
        out[t] = 1 - surv
    return pd.Series(out, name="cumulative Form D")
