"""Explanatory variables for each Reg CF campaign, as known when the Form C is filed.

Every variable comes from the *initial* Form C (the accession number stored in
``offerings.parquet``) or from data published before its filing date, so that a
model never sees information from after launch. Amendments (C/A) can extend the
deadline or change the target after launch, so they are not used here.

Main entry point: :func:`build_features`.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.cf_data import parse_dates

ROOT = Path(__file__).resolve().parents[1]
FRED_DIR = ROOT / "data" / "raw" / "fred"

# --- Regulatory periods -----------------------------------------------------
# Temporary COVID-19 relief (Release 33-10781, May 2020, extended twice): applied to
# offerings initiated from 4 May 2020 to 28 Aug 2022.
COVID_START, COVID_END = pd.Timestamp("2020-05-04"), pd.Timestamp("2022-08-28")
# Cap raised from $1.07M to $5M per 12 months (Release 33-10884, published in the
# Federal Register on 14 Jan 2021, effective 60 days later).
CAP_5M_START = pd.Timestamp("2021-03-15")

# --- Constant dollars -------------------------------------------------------
CPI_BASE_YEAR = 2024  # amounts are expressed in average-2024 dollars

# --- FRED series and their publication lag (months before the Form C month) --
# Market series are known almost at once: use the previous month (m-1).
# Macro series are published with about a month of delay: use m-2.
FRED_LAGS = {"NASDAQCOM": 1, "VIXCLS": 1, "FEDFUNDS": 1,
             "UMCSENT": 2, "BABATOTALSAUS": 2, "CPIAUCSL": 2}

# Category levels (top states, platforms kept apart) are chosen from campaigns filed
# before this date only, the start of the test period in src.models, so the test
# period never shapes how the inputs are coded.
REFERENCE_END = pd.Timestamp("2022-01-01")

# Platforms (COMMISSIONCIK) grouped by brand (names checked against COMPANYNAME in
# ISSUER_INFORMATION); platforms with fewer than MIN_PLATFORM_CAMPAIGNS campaigns
# before REFERENCE_END are pooled as "Other".
PLATFORM_BRANDS = {
    "0001670254": "Wefunder", "0001665160": "StartEngine", "0001725012": "StartEngine",
    "0001705726": "Honeycomb", "0001746059": "Mainvest", "0001751525": "Republic",
    "0001672732": "Republic", "0001669191": "Netcapital", "0001603038": "SeedInvest",
    "0001872856": "DealMaker", "0001707214": "SMBX", "0001667145": "truCrowd",
    "0001478147": "MicroVenture", "0001817013": "PicMii",
}
MIN_PLATFORM_CAMPAIGNS = 100

FIN_COLS = {  # short name -> DISCLOSURE column (most recent fiscal year unless _PRIOR)
    "ASSETS": "TOTALASSETMOSTRECENTFISCALYEAR", "ASSETS_PRIOR": "TOTALASSETPRIORFISCALYEAR",
    "CASH": "CASHEQUIMOSTRECENTFISCALYEAR", "RECEIVABLES": "ACTRECEIVEDRECENTFISCALYEAR",
    "ST_DEBT": "SHORTTERMDEBTMRECENTFISCALYEAR", "LT_DEBT": "LONGTERMDEBTRECENTFISCALYEAR",
    "REVENUE": "REVENUEMOSTRECENTFISCALYEAR", "REVENUE_PRIOR": "REVENUEPRIORFISCALYEAR",
    "COGS": "COSTGOODSSOLDRECENTFISCALYEAR", "NET_INCOME": "NETINCOMEMOSTRECENTFISCALYEAR",
    "NET_INCOME_PRIOR": "NETINCOMEPRIORFISCALYEAR", "EMPLOYEES": "CURRENTEMPLOYEES",
}

# Candidate inputs, all known at the Form C. Everything else in the output table
# (targets, sample flags, post-launch information such as FD_DURING or N_CU) must
# not be used as a feature.
NUMERIC_FEATURES = [
    "LOG_TARGET_REAL", "LOG_MAX_REAL", "LOG_MAX_TO_TARGET", "DURATION_DAYS", "FEE_PCT",
    "LOG_REVENUE", "REVENUE_GROWTH", "ZERO_REVENUE", "LOG_ASSETS", "SLOG_NET_INCOME",
    "PROFITABLE", "NET_MARGIN", "DEBT_TO_ASSETS", "CASH_TO_ASSETS", "LOG_EMPLOYEES",
    "AGE_YEARS", "DELAWARE", "OVERSUB_ACCEPTED", "FD_BEFORE", "N_PRIOR_CF",
    "COVID_RULES", "CAP_5M",
    "NASDAQ_RET12", "VIX", "FEDFUNDS", "UMCSENT", "BUSAPP_YOY",
]
CATEGORICAL_FEATURES = ["LEGAL_FORM", "SECURITY", "PLATFORM", "STATE"]

# Calendar variables: regulatory periods and market/macro conditions. With a time
# split they cannot be told apart from the period itself (CAP_5M equals 1 for every
# test campaign; consumer sentiment and the Fed funds rate leave the training range),
# so the main models leave them out and a robustness check adds them back.
PERIOD_FEATURES = ["COVID_RULES", "CAP_5M", "NASDAQ_RET12", "VIX", "FEDFUNDS", "UMCSENT", "BUSAPP_YOY"]
MODEL_NUMERIC_FEATURES = [c for c in NUMERIC_FEATURES if c not in PERIOD_FEATURES]


# --- Small helpers -----------------------------------------------------------
def slog(x: pd.Series) -> pd.Series:
    """Signed log: sign(x) * log(1 + |x|). Keeps the sign of losses, compresses scale."""
    return np.sign(x) * np.log1p(np.abs(x))


def safe_ratio(num: pd.Series, den: pd.Series, clip: tuple[float, float]) -> pd.Series:
    """num / den, NaN when den <= 0, clipped to ``clip`` to tame a few absurd values."""
    return (num / den.where(den > 0)).clip(*clip)


def sym_growth(now: pd.Series, before: pd.Series) -> pd.Series:
    """Symmetric growth (now - before) / mean(|now|, |before|), in [-2, 2].

    Unlike the usual growth rate it is defined when last year's value is 0
    (it then equals 2), and 0 when both years are 0.
    """
    den = (now.abs() + before.abs()) / 2
    g = (now - before) / den.where(den > 0)
    return g.mask((den == 0), 0.0)  # both years 0 -> 0; a missing year stays NaN


_PCT_TEXT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", re.I)


def parse_fee(text: str | float) -> float:
    """First percentage in the platform-compensation text ("6% of the amount raised"), NaN if none."""
    if not isinstance(text, str):
        return np.nan
    m = _PCT_TEXT.search(text)
    return float(m.group(1)) if m and float(m.group(1)) <= 30 else np.nan


def security_class(kind: pd.Series, other: pd.Series) -> pd.Series:
    """Security type in six groups: SAFE, Convertible note, Debt, Common, Preferred, Other.

    SECURITYOFFEREDTYPE is "Other" for over 40 % of offerings; the free-text
    description then decides (SAFEs and convertible notes are most of them).
    """
    desc = other.fillna("").str.lower()
    out = kind.map({"Common Stock": "Common", "Preferred Stock": "Preferred",
                    "Debt": "Debt"}).fillna("Other")
    is_other = kind.eq("Other") | kind.isna()
    rules = [  # order matters: "convertible note" before "note", "safe" before "units"
        ("SAFE", r"\bsafe\b|simple agreement for future equity|crowd ?safe"),
        ("Convertible note", r"convertible|crowd ?note"),
        ("Debt", r"\bnote|loan|debt|bond|revenue (?:shar|particip)"),
        ("Preferred", r"preferred"),
        ("Common", r"common|membership|\bunits?\b|interests?"),
    ]
    done = pd.Series(False, index=kind.index)
    for label, pattern in rules:
        hit = is_other & ~done & desc.str.contains(pattern, regex=True)
        out[hit] = label
        done |= hit
    return out


# --- FRED ----------------------------------------------------------------------
def read_fred(series: str, fred_dir: Path = FRED_DIR) -> pd.Series:
    """Monthly average of a FRED series, indexed by month start.

    A month with no observation takes the last published value (e.g. the CPI for
    October 2025 was never released because of the federal shutdown).
    """
    df = pd.read_csv(fred_dir / f"{series}.csv", parse_dates=["observation_date"], na_values=".")
    s = df.set_index("observation_date")[series].astype(float)
    return s.resample("MS").mean().ffill()


def cpi_factor(months: pd.Series, fred_dir: Path = FRED_DIR) -> pd.Series:
    """Multiply a nominal amount by this to get average-CPI_BASE_YEAR dollars.

    Uses the CPI of month m-2, the latest figure published when the Form C is filed.
    """
    cpi = read_fred("CPIAUCSL", fred_dir)
    base = cpi[str(CPI_BASE_YEAR)].mean()
    lagged = cpi.reindex(months - pd.DateOffset(months=FRED_LAGS["CPIAUCSL"])).to_numpy()
    return pd.Series(base / lagged, index=months.index)


def macro_features(months: pd.Series, fred_dir: Path = FRED_DIR) -> pd.DataFrame:
    """Market and macro conditions for each filing month, lagged as in FRED_LAGS."""
    def at(series: str, values: pd.Series) -> np.ndarray:
        return values.reindex(months - pd.DateOffset(months=FRED_LAGS[series])).to_numpy()

    nasdaq = read_fred("NASDAQCOM", fred_dir)
    busapp = read_fred("BABATOTALSAUS", fred_dir)
    return pd.DataFrame({
        "NASDAQ_RET12": at("NASDAQCOM", np.log(nasdaq / nasdaq.shift(12))),
        "VIX": at("VIXCLS", read_fred("VIXCLS", fred_dir)),
        "FEDFUNDS": at("FEDFUNDS", read_fred("FEDFUNDS", fred_dir)),
        "UMCSENT": at("UMCSENT", read_fred("UMCSENT", fred_dir)),
        "BUSAPP_YOY": at("BABATOTALSAUS", busapp / busapp.shift(12) - 1),
    }, index=months.index)


# --- Main builder --------------------------------------------------------------
def build_features(off: pd.DataFrame, dis: pd.DataFrame, iss: pd.DataFrame,
                   sub: pd.DataFrame, fred_dir: Path = FRED_DIR) -> pd.DataFrame:
    """One row per campaign: ``off`` (from offerings.parquet) plus the explanatory variables.

    ``dis``, ``iss``, ``sub`` are the stacked DISCLOSURE, ISSUER_INFORMATION and
    SUBMISSION tables from ``src.cf_data.read_table``. Columns of ``off`` are kept
    (targets, flags); new columns are listed in NUMERIC_FEATURES and
    CATEGORICAL_FEATURES, plus a few raw helpers (nominal amounts, YEAR).
    """
    acc = off[["ACCESSION_NUMBER"]].reset_index()
    d = acc.merge(dis.drop_duplicates("ACCESSION_NUMBER"), on="ACCESSION_NUMBER", how="left")
    i = acc.merge(iss.drop_duplicates("ACCESSION_NUMBER"), on="ACCESSION_NUMBER", how="left")
    d, i = d.set_index("FILE_NUMBER").loc[off.index], i.set_index("FILE_NUMBER").loc[off.index]
    out = off.copy()

    month = off.C_DATE.dt.to_period("M").dt.to_timestamp()
    real = cpi_factor(month, fred_dir)
    num = {k: pd.to_numeric(d[v], errors="coerce") for k, v in FIN_COLS.items()}

    # Offering terms, from the initial Form C (not later amendments).
    target0 = pd.to_numeric(d.OFFERINGAMOUNT, errors="coerce")
    max0 = pd.to_numeric(d.MAXIMUMOFFERINGAMOUNT, errors="coerce")
    deadline0 = parse_dates(d.DEADLINEDATE)
    out["TARGET_NOMINAL"] = target0
    out["TARGET_REAL"] = target0 * real
    out["LOG_TARGET_REAL"] = np.log(out.TARGET_REAL.where(target0 >= 1000))
    out["LOG_MAX_REAL"] = np.log((max0 * real).where(max0 >= 1000))
    out["LOG_MAX_TO_TARGET"] = np.log(safe_ratio(max0, target0.where(target0 >= 1000), (1, 1000)))
    duration = (deadline0 - off.C_DATE).dt.days
    out["DURATION_DAYS"] = duration.where(duration.between(1, 3 * 365))
    out["FEE_PCT"] = d.COMPENSATIONAMOUNT.map(parse_fee)
    out["OVERSUB_ACCEPTED"] = (d.OVERSUBSCRIPTIONACCEPTED == "Y").astype(float)
    out["SECURITY"] = security_class(d.SECURITYOFFEREDTYPE, d.SECURITYOFFEREDOTHERDESC)

    # Financial statements (most recent fiscal year, in constant dollars for levels).
    rev, rev0 = num["REVENUE"], num["REVENUE_PRIOR"]
    assets, ni = num["ASSETS"], num["NET_INCOME"]
    out["REVENUE_REAL"] = rev * real
    out["LOG_REVENUE"] = np.log1p((rev * real).clip(lower=0))
    out["REVENUE_GROWTH"] = sym_growth(rev, rev0)
    out["ZERO_REVENUE"] = (rev <= 0).astype(float).where(rev.notna())
    out["LOG_ASSETS"] = np.log1p((assets * real).clip(lower=0))
    out["SLOG_NET_INCOME"] = slog(ni * real)
    out["PROFITABLE"] = (ni > 0).astype(float).where(ni.notna())
    out["NET_MARGIN"] = safe_ratio(ni, rev, (-10, 1))
    out["DEBT_TO_ASSETS"] = safe_ratio(num["ST_DEBT"] + num["LT_DEBT"], assets, (0, 10))
    out["CASH_TO_ASSETS"] = safe_ratio(num["CASH"], assets, (0, 1))
    out["LOG_EMPLOYEES"] = np.log1p(num["EMPLOYEES"].clip(lower=0, upper=10_000))

    # Issuer.
    inc = parse_dates(i.DATEINCORPORATION)
    age = (off.C_DATE - inc).dt.days / 365.25
    out["AGE_YEARS"] = age.where(age.between(0, 100))
    out["LEGAL_FORM"] = i.LEGALSTATUSFORM.map(
        {"Corporation": "Corporation", "Limited Liability Company": "LLC"}).fillna("Other")
    out["DELAWARE"] = (i.JURISDICTIONORGANIZATION == "DE").astype(float)
    ref = (off.C_DATE < REFERENCE_END).to_numpy()
    state = i.STATEORCOUNTRY.fillna("Other")
    top_states = state[ref].value_counts().index[:10]
    out["STATE"] = state.where(state.isin(top_states), "Other")
    brand = i.COMMISSIONCIK.str.zfill(10).map(PLATFORM_BRANDS).fillna("Other")
    kept = brand[ref].value_counts().loc[lambda n: n >= MIN_PLATFORM_CAMPAIGNS].index
    out["PLATFORM"] = brand.where(brand.isin(kept), "Other")
    out["N_PRIOR_CF"] = prior_campaigns(off)

    # Calendar and regulatory periods (by Form C filing date).
    out["YEAR"] = off.C_DATE.dt.year
    out["COVID_RULES"] = off.C_DATE.between(COVID_START, COVID_END).astype(float)
    out["CAP_5M"] = (off.C_DATE >= CAP_5M_START).astype(float)
    out["FD_BEFORE"] = off.FD_BEFORE.astype(float)

    # Market and macro conditions.
    out = out.join(macro_features(month, fred_dir))
    return out


def prior_campaigns(off: pd.DataFrame) -> pd.Series:
    """Number of earlier Reg CF campaigns (Form C) by the same issuer CIK."""
    order = off.reset_index().sort_values(["CIK", "C_DATE", "FILE_NUMBER"])
    n = order.groupby("CIK").cumcount()
    return pd.Series(n.to_numpy(), index=order.FILE_NUMBER).reindex(off.index).astype(float)


# --- Extension fixed in reports/preregistration.md ----------------------------------
# Variable groups added to the main features in notebooks/06_extended.ipynb. A group is
# kept only if it raises the cross-validated ROC-AUC (see the pre-registration).
# The sector group (SIC code) was dropped: only 2 of a random sample of 50 issuers have
# a SIC code in EDGAR (threshold: 70 %).
EXTENDED_GROUPS = {
    "team": ["N_SIGNERS", "HAS_CFO"],
    "balance-sheet growth": ["ASSET_GROWTH", "CASH_GROWTH", "DEBT_GROWTH"],
    "reach": ["N_JURISDICTIONS"],
    "location": ["VC_HUB"],
}
EXTENDED_FEATURES = [c for cols in EXTENDED_GROUPS.values() for c in cols]

_CFO = re.compile(r"\bcfo\b|chief financial|finance|treasurer", re.I)
# The three largest U.S. venture-capital hubs, cities fixed in the pre-registration.
VC_HUB_CITIES = {
    "CA": {"SAN FRANCISCO", "OAKLAND", "BERKELEY", "SAN JOSE", "PALO ALTO", "MOUNTAIN VIEW",
           "MENLO PARK", "REDWOOD CITY", "SAN MATEO", "SUNNYVALE", "SANTA CLARA", "CUPERTINO",
           "EMERYVILLE", "SOUTH SAN FRANCISCO"},
    "NY": {"NEW YORK", "BROOKLYN", "QUEENS", "BRONX", "STATEN ISLAND", "LONG ISLAND CITY"},
    "MA": {"BOSTON", "CAMBRIDGE", "SOMERVILLE"},
}


def _city(city: pd.Series) -> pd.Series:
    """Upper case, no punctuation, single spaces ("New York, " -> "NEW YORK")."""
    return city.fillna("").str.upper().str.replace(r"[^A-Z ]", " ", regex=True).str.split().str.join(" ")


def extended_features(off: pd.DataFrame, dis: pd.DataFrame, iss: pd.DataFrame,
                      sig: pd.DataFrame, jur: pd.DataFrame) -> pd.DataFrame:
    """The pre-registered extension variables, from the initial Form C of each campaign.

    ``sig`` and ``jur`` are the stacked SIGNATURE and ISSUER_JURISDICTIONS tables.
    """
    acc = off.ACCESSION_NUMBER
    d = dis.drop_duplicates("ACCESSION_NUMBER").set_index("ACCESSION_NUMBER")
    i = iss.drop_duplicates("ACCESSION_NUMBER").set_index("ACCESSION_NUMBER")
    num = lambda col: pd.to_numeric(acc.map(d[col]), errors="coerce")
    out = pd.DataFrame(index=off.index)

    s = sig[sig.ACCESSION_NUMBER.isin(set(acc))]
    out["N_SIGNERS"] = acc.map(s.groupby("ACCESSION_NUMBER").PERSONSIGNATURE.nunique()).astype(float)
    out["HAS_CFO"] = acc.map(s.groupby("ACCESSION_NUMBER").PERSONTITLE.apply(
        lambda t: float(t.fillna("").str.contains(_CFO).any())))

    debt_now = num("SHORTTERMDEBTMRECENTFISCALYEAR") + num("LONGTERMDEBTRECENTFISCALYEAR")
    debt_before = num("SHORTTERMDEBTPRIORFISCALYEAR") + num("LONGTERMDEBTPRIORFISCALYEAR")
    out["ASSET_GROWTH"] = sym_growth(num("TOTALASSETMOSTRECENTFISCALYEAR"), num("TOTALASSETPRIORFISCALYEAR"))
    out["CASH_GROWTH"] = sym_growth(num("CASHEQUIMOSTRECENTFISCALYEAR"), num("CASHEQUIPRIORFISCALYEAR"))
    out["DEBT_GROWTH"] = sym_growth(debt_now, debt_before)

    j = jur[jur.ACCESSION_NUMBER.isin(set(acc))]
    out["N_JURISDICTIONS"] = acc.map(j.groupby("ACCESSION_NUMBER").ISSUEJURISDICTIONSECUROFFERING.nunique()).astype(float)

    city, state = _city(acc.map(i.CITY)), acc.map(i.STATEORCOUNTRY).fillna("")
    out["VC_HUB"] = [float(c in VC_HUB_CITIES.get(st, ())) for c, st in zip(city, state)]
    return out
