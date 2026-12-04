"""Unit tests for the C-U progress-update parsers (run with ``pytest`` from the repo root).

Cases are real progress-update texts, including the ones that broke earlier versions
of the parser (comma-space and dot thousands separators, dotted and dashed dates,
"percent" written in words, texts matching both the failure and the success pattern).
"""
import math

import pytest

from src.targets import parse_amount, parse_outcome, parse_percent


@pytest.mark.parametrize("text, expected", [
    ("At the close of the offering, the issuer closed on $52,410 and 11,254 number of securities.", 52_410),
    ("The Issuer raised approximately $45,575 during the offering period.", 45_575),
    ("The issuer raised approximately $104, 973", 104_973),
    ("raised $102.100 against the goal of raising $100,000", 102_100),
    ("$313.038 IN INVESTMENTS", 313_038),
    ("Total raised 1.234.567 from 300 investors", 1_234_567),
    ("The company raised $1.2 million", 1_200_000),
    ("The company raised $2.125 million", 2_125_000),
    ("We raised $50k.", 50_000),
    ("Closed on April 24, 2021 with $25,000.00 raised", 25_000),
    ("$1.00 per share; total raised $12,000", 12_000),
    ("At the close of the offering, the issuer closed on $105,874.32.00 and 98,655 number of securities.", 105_874.32),
    ("Total raised $34,550/", 34_550),
])
def test_parse_amount(text, expected):
    assert parse_amount(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", [
    "Early close, Issuance Date 08.15.2025.",
    "Extending Raise date to 04-12-2023",
    "Issuance date 11/07/2024.",
    "100 percent of minimum target raised",
    "Offering closed.",
    "Due to COVID-19, the Form C-AR will be filed no later than 6/30/21.",
    "As of 8-29-25, the issuer has received commitments equal to at least 100% of the target.",
])
def test_parse_amount_none(text):
    assert math.isnan(parse_amount(text))


@pytest.mark.parametrize("text, expected", [
    ("100% of target amount reached", 100),
    ("50% and 100% of target amount reached", 100),
    ("100 percent of minimum target raised", 100),
    ("75 per cent of the goal", 75),
])
def test_parse_percent(text, expected):
    assert parse_percent(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Offering Closed Unsuccessfully", 0),
    ("Offering Closed Unsucessfully", 0),
    ("Offering Closed Unsuccesfully", 0),
    ("The company failed to reach its target amount", 0),  # also matches the success pattern
    ("The offering was cancelled and funds returned to investors", 0),
    ("Minimum target goal and target date have both been reached.", 1),
    ("The offering closed successfully", 1),
    ("The issuer raised the maximum", 1),
    ("Project has been fully funded.", 1),
])
def test_parse_outcome(text, expected):
    assert parse_outcome(text) == expected


def test_parse_outcome_unknown():
    assert math.isnan(parse_outcome("Offering closed."))
