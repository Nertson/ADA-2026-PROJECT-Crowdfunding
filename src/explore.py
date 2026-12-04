"""Small helpers for the descriptive analysis (notebooks/04_explore.ipynb)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def rate_by(df: pd.DataFrame, by: str, target: str, min_n: int = 30) -> pd.DataFrame:
    """Share of ``target == 1`` per group of ``by``, with the count and a 95 % Wilson interval.

    Groups with fewer than ``min_n`` campaigns are dropped (rates too noisy).
    """
    g = df.dropna(subset=[target]).groupby(by, observed=True)[target]
    out = pd.DataFrame({"n": g.size(), "rate": g.mean()})
    out = out[out.n >= min_n]
    z, n, p = 1.96, out.n, out.rate
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return out.assign(low=centre - half, high=centre + half)


def plot_rate(table: pd.DataFrame, ax: plt.Axes, title: str, overall: float | None = None,
              sort: bool = False) -> None:
    """Horizontal bars of a ``rate_by`` table with error bars and campaign counts."""
    t = table.sort_values("rate") if sort else table.iloc[::-1]
    y = np.arange(len(t))
    err = np.vstack([t.rate - t.low, t.high - t.rate])
    ax.barh(y, t.rate, xerr=err, color="#4C72B0", ecolor="0.4", capsize=2)
    ax.set_yticks(y, [f"{i} (n={n:,})" for i, n in zip(t.index, t.n)])
    if overall is not None:
        ax.axvline(overall, color="0.3", ls="--", lw=1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:g}%")
    ax.set_title(title)
