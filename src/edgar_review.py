"""Fetch the EDGAR filings of the manual-check sample, for an independent review of the success target.

For each sampled offering, writes the list of its filings (by FILE_NUMBER), the
progress-update text of every C-U and withdrawal, and the dates of the issuer's
later annual reports to ``data/processed/edgar_evidence.txt``. Only the inputs a
reviewer needs are used (file number, CIK, dates, target), not the parser's
answers, so the review stays blind.

The SEC requires a User-Agent naming a contact; it is read from the ``SEC_UA``
environment variable, which the user sets.

Usage (from the repo root)::

    SEC_UA="Your Name your.email@example.com" python -m src.edgar_review       # sample of 50
    SEC_UA="Your Name your.email@example.com" python -m src.edgar_review \\
        --sample data/processed/manual_check_100.csv --out data/processed/edgar_evidence_100.txt
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "processed" / "manual_check_sample.csv"
EVIDENCE = ROOT / "data" / "processed" / "edgar_evidence.txt"
BLIND_COLUMNS = ["FILE_NUMBER", "CIK", "C_DATE", "DEADLINE", "TARGET"]


def _get(url: str, headers: dict) -> requests.Response:
    """GET with up to three tries; ~0.15 s between requests keeps under the SEC's 10 per second."""
    for _ in range(3):
        r = requests.get(url, headers=headers, timeout=30)
        time.sleep(0.15)
        if r.status_code == 200 and r.content:
            return r
        time.sleep(1)
    raise RuntimeError(f"HTTP {r.status_code} for {url}")


def _filings(cik: str, headers: dict) -> pd.DataFrame:
    """All filings of one issuer from the EDGAR submissions API (recent page plus older pages)."""
    sub = _get(f"https://data.sec.gov/submissions/CIK{cik}.json", headers).json()
    pages = [sub["filings"]["recent"]]
    pages += [_get(f"https://data.sec.gov/submissions/{f['name']}", headers).json()
              for f in sub["filings"].get("files", [])]
    cols = ["form", "fileNumber", "filingDate", "accessionNumber"]
    return pd.concat([pd.DataFrame({c: p[c] for c in cols}) for p in pages], ignore_index=True)


def evidence_block(row: pd.Series, headers: dict) -> list[str]:
    """Text lines describing one offering's outcome-relevant filings."""
    df = _filings(row.CIK, headers)
    mine = df[df.fileNumber == row.FILE_NUMBER].sort_values("filingDate")
    lines = [f"=== FILE_NUMBER {row.FILE_NUMBER} | CIK {row.CIK} | Form C {row.C_DATE} | "
             f"DEADLINE {row.DEADLINE} | TARGET ${float(row.TARGET):,.2f}",
             "filings with this file number: "
             + "; ".join(f"{f} {d}" for f, d in zip(mine.form, mine.filingDate))]
    for _, f in mine[mine.form.str.match(r"C-U|C-W|C/A-W")].iterrows():
        url = (f"https://www.sec.gov/Archives/edgar/data/{int(row.CIK)}/"
               f"{f.accessionNumber.replace('-', '')}/primary_doc.xml")
        xml = _get(url, headers).text
        text = " | ".join(re.sub(r"\s+", " ", m)
                          for m in re.findall(r"<(?:\w+:)?progressUpdate>(.*?)</", xml, re.S))
        lines.append(f"  {f.form} {f.filingDate}: progress update text = {text or '(none)'}")
    later_ar = df[df.form.str.startswith("C-AR") & (df.filingDate > row.DEADLINE)].filingDate.tolist()
    lines.append(f"  annual reports (C-AR) by this issuer after the deadline: {later_ar[:5] or 'none'}")
    return lines


def main(sample: Path = SAMPLE, out: Path = EVIDENCE) -> None:
    headers = {"User-Agent": os.environ["SEC_UA"]}
    # Shuffled so the order does not reveal the sampling strata (success / failure / withdrawn).
    rows = pd.read_csv(sample, dtype=str)[BLIND_COLUMNS].sample(frac=1, random_state=7)
    lines = []
    for _, row in rows.iterrows():
        lines += evidence_block(row, headers)
        print(row.FILE_NUMBER, flush=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sample", type=Path, default=SAMPLE, help="CSV with the columns " + ", ".join(BLIND_COLUMNS))
    p.add_argument("--out", type=Path, default=EVIDENCE, help="evidence file to write")
    args = p.parse_args()
    main(args.sample.resolve(), args.out.resolve())
