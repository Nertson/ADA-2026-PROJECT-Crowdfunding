"""Unit tests for the duration-model helpers (run with ``pytest`` from the repo root)."""
import numpy as np
import pandas as pd

from src.survival import concordance, event_times, kaplan_meier, person_months


def _toy():
    off = pd.DataFrame({
        "CIK": ["A", "B", "C", None],
        "C_DATE": pd.to_datetime(["2020-01-01"] * 4),
        "DEADLINE": pd.to_datetime(["2020-03-15", "2020-03-15", "2020-03-15", "2020-03-15"]),
    }, index=["a", "b", "c", "d"])
    formd = pd.DataFrame({
        "CIK": ["A", "A", "B", "Z"],
        "DATE": pd.to_datetime(["2020-02-01", "2020-05-20", "2021-01-10", "2020-12-31"]),
        "SUBMISSIONTYPE": ["D", "D", "D/A", "D"],
    })
    return off, formd


def test_event_times():
    off, formd = _toy()
    t = event_times(off, formd, data_end=pd.Timestamp("2020-12-31"))
    # A: Form D before the deadline is ignored; the next one is 2 months + 5 days after it -> month 3.
    assert (t.loc["a", "T"], t.loc["a", "E"]) == (3, 1)
    # B: only an amendment (D/A), so censored at the data end: 15 Mar -> 15 Dec is 9 full months.
    assert (t.loc["b", "T"], t.loc["b", "E"]) == (9, 0)
    assert (t.loc["c", "T"], t.loc["c", "E"]) == (9, 0)
    # D: no CIK, no follow-up.
    assert t.loc["d", "T"] == 0


def test_person_months():
    off, formd = _toy()
    t = event_times(off, formd, data_end=pd.Timestamp("2020-12-31"))
    pm = person_months(off, t)
    assert len(pm) == 3 + 9 + 9
    assert pm.EVENT.sum() == 1
    a = pm.loc["a"]
    assert list(a.MONTH) == [1, 2, 3] and list(a.EVENT) == [0, 0, 1]


def test_concordance():
    T = np.array([1, 2, 3, 4])
    E = np.array([1, 1, 1, 0])
    assert concordance(T, E, np.array([4, 3, 2, 1])) == 1.0
    assert concordance(T, E, np.array([1, 2, 3, 4])) == 0.0
    assert concordance(T, E, np.ones(4)) == 0.5


def test_kaplan_meier():
    T = pd.Series([1, 2, 2, 3])
    E = pd.Series([1, 0, 1, 0])
    km = kaplan_meier(T, E, max_months=3)
    assert km[1] == 0.25                  # 1 event among 4 at risk
    assert np.isclose(km[2], 1 - 0.75 * (1 - 1 / 3))  # 1 event among 3 at risk
    assert km[3] == km[2]                 # censoring only
