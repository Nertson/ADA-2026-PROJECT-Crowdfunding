"""Read the EDGAR ``submissions`` files of the Reg CF issuers (downloaded by ``src.download``).

Each issuer has ``data/raw/submissions/CIK##########.json`` (recent filings, SIC code)
and, for long histories, extra pages listed in it. Used by the pre-registered
extension (reports/preregistration.md): the SIC coverage check and the broader
"institutional capital" target.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUB_DIR = ROOT / "data" / "raw" / "submissions"

# Registered or Regulation A offerings counted as institutional capital besides Form D.
INSTITUTIONAL_FORMS = {"1-A", "S-1", "F-1", "10-12B", "10-12G"}
COVERAGE_SAMPLE, COVERAGE_SEED, COVERAGE_THRESHOLD = 50, 0, 0.70


def _load(cik: str, sub_dir: Path = SUB_DIR) -> dict | None:
    path = sub_dir / f"CIK{cik}.json"
    return json.loads(path.read_text()) if path.exists() else None


def sic_coverage(ciks: list[str], sub_dir: Path = SUB_DIR) -> tuple[float, pd.DataFrame]:
    """Share of a fixed random sample of issuers that have a SIC code (the pre-registered check).

    Uses the same sample as ``python -m src.download --only submissions --sample 50``.
    """
    sample = sorted(random.Random(COVERAGE_SEED).sample(sorted(ciks), COVERAGE_SAMPLE))
    rows = []
    for cik in sample:
        j = _load(cik, sub_dir)
        if j is None:
            raise FileNotFoundError(f"{sub_dir / f'CIK{cik}.json'} missing: run "
                                    "python -m src.download --only submissions --sample 50")
        sic = str(j.get("sic") or "").strip()
        rows.append({"CIK": cik, "SIC": sic or None, "description": j.get("sicDescription") or None})
    table = pd.DataFrame(rows)
    return table.SIC.notna().mean(), table


def filings(ciks: list[str], sub_dir: Path = SUB_DIR) -> pd.DataFrame:
    """Every filing (form type and date) of the given issuers, all pages of their history."""
    frames, missing = [], []
    for cik in ciks:
        j = _load(cik, sub_dir)
        if j is None:
            missing.append(cik)
            continue
        pages = [j["filings"]["recent"]]
        pages += [json.loads((sub_dir / f["name"]).read_text()) for f in j["filings"].get("files", [])]
        for p in pages:
            frames.append(pd.DataFrame({"CIK": cik, "FORM": p["form"], "DATE": p["filingDate"]}))
    if missing:
        raise FileNotFoundError(f"{len(missing)} submissions files missing (e.g. CIK{missing[0]}.json): "
                                "run python -m src.download --only submissions")
    out = pd.concat(frames, ignore_index=True)
    out["DATE"] = pd.to_datetime(out.DATE)
    return out


def add_institutional(off: pd.DataFrame, history: pd.DataFrame, y_formd: pd.Series,
                      months: int = 24) -> pd.Series:
    """``Y_INSTITUTIONAL``: ``y_formd``, or an INSTITUTIONAL_FORMS filing by the same CIK in the window."""
    end = off.DEADLINE.fillna(off.C_DATE + pd.Timedelta(days=120))
    w = pd.DataFrame({"FILE_NUMBER": off.index, "CIK": off.CIK.values, "END": end.values,
                      "STOP": (end + pd.DateOffset(months=months)).values})
    m = w.merge(history[history.FORM.isin(INSTITUTIONAL_FORMS)], on="CIK")
    hit = set(m.loc[(m.DATE > m.END) & (m.DATE <= m.STOP), "FILE_NUMBER"])
    return (y_formd.astype(bool) | off.index.isin(hit)).rename("Y_INSTITUTIONAL")
