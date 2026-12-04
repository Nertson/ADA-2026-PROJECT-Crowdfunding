# Blind review of the success target — prompt and settings

Used to produce `data/processed/llm_review.csv` from `data/processed/edgar_evidence.txt`
(written by `python -m src.edgar_review`).

- **Date:** 2026-12-04
- **Tool:** Claude Code subagent, model Claude Sonnet (Anthropic), run once; the output is saved, not regenerated.
- **Blindness:** the reviewer saw only the evidence file (file number, CIK, dates, target, filings and their
  progress-update texts). It had no internet access and no access to the parser's answers
  (`Y_SUCCESS`, `Y_SOURCE`, `AMOUNT_RAISED` in `manual_check_sample.csv`), and was told to judge each
  block itself rather than write parsing rules.

## Prompt (paths shortened)

> Task: decide, for 50 U.S. Regulation Crowdfunding offerings, whether each campaign reached its funding
> target. This is a blind validation of an automated parser, so use ONLY the evidence file below. Do not
> access the internet, do not open any other file, and do not write code that parses the text with rules:
> read each block yourself and judge it as a careful human analyst would.
>
> Evidence file: `edgar_evidence.txt`. Each block starts with `=== FILE_NUMBER ...` and gives the Form C
> date, the offering DEADLINE, the TARGET (minimum offering amount, USD), the list of filings for that
> offering (C, C/A amendments, C-U progress updates, C-W withdrawals…), the text of every C-U / withdrawal
> progress update, and the dates of the issuer's later annual reports (C-AR).
>
> Decision rule:
> - REVIEW_SUCCESS = 1 if the amount raised is >= TARGET, or the text says the target/minimum was reached
>   or the offering was fully funded / 100%+.
> - REVIEW_SUCCESS = 0 if the final amount is below TARGET, or the text says the offering failed / was
>   cancelled / funds were returned, or the offering was withdrawn (C-W) with no evidence of money raised.
> - Prefer the last C-U filed on or after the deadline. An interim update below 100% filed before the
>   deadline is not a final outcome. Counts of securities/shares/units/investors are not dollar amounts.
> - If the evidence does not let you conclude (e.g. no C-U and no withdrawal; a C-AR date alone is not
>   enough), leave REVIEW_SUCCESS empty and CONFIDENCE low. Never guess.
>
> Write `llm_review.csv` with exactly 50 rows and columns: FILE_NUMBER, REVIEW_SUCCESS (1/0/empty),
> REVIEW_AMOUNT (USD raised if stated, else empty), EVIDENCE (≤ 200 chars: which filing and the decisive
> words), CONFIDENCE (high/medium/low).
