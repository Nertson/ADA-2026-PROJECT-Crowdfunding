# Blind LLM review of the 100-offering sample — prompt and settings

Second, independent check of the success target on the proportional sample of
`data/processed/manual_check_100.csv`, alongside the author's own check by hand
(`MANUAL_SUCCESS` in that file, the check fixed in `reports/preregistration.md`).
It adds a reviewer; it does not replace the human check.

**Steps**

1. Fetch the evidence (from the repo root; your own name and email for the SEC):

   ```bash
   SEC_UA="Your Name your.email@example.com" python -m src.edgar_review \
       --sample data/processed/manual_check_100.csv --out data/processed/edgar_evidence_100.txt
   ```

2. Open a **new** conversation with an AI assistant (no earlier context about this project),
   attach `data/processed/edgar_evidence_100.txt`, paste the prompt below, and save its answer
   as `data/processed/llm_review_100.csv`.
3. Record here the tool, the model and the date, then run `00_feasibility`: its last section
   compares the reviewer, the author and the parser.

**Settings used** (fill in), 4 December 2026, same prompt and evidence file, each in a new conversation:
- reviewer A → `data/processed/llm_review_100.csv`: ChatGPT (OpenAI), model GPT-5;
- reviewer B → `data/processed/llm_review_100_b.csv`: Claude (Anthropic), model Claude Sonnet 5.

## Prompt

> You are checking 100 U.S. Regulation Crowdfunding offerings, to measure the error rate of an
> automated text parser. Decide for each offering whether the campaign reached its funding
> target. Use ONLY the attached file `edgar_evidence_100.txt`: do not browse the internet and do
> not use anything you may know about these companies. Do not write code or rules that parse the
> text: read each block yourself and judge it as a careful analyst would.
>
> Each block starts with `=== FILE_NUMBER ...` and gives the Form C date, the offering DEADLINE,
> the TARGET (the minimum offering amount, in USD), the list of filings of that offering (C, C/A
> amendments, C-U progress updates, C-W withdrawals, …), the text of every progress update or
> withdrawal, and the dates of the issuer's later annual reports (C-AR).
>
> Decision rule:
> - REVIEW_SUCCESS = 1 if the amount raised is at least the TARGET, or the text says the target
>   or minimum was reached, or the offering was fully funded, or 100 % or more was reached.
> - REVIEW_SUCCESS = 0 if the final amount is below the TARGET, or the text says the offering
>   failed, was cancelled or that funds were returned, or the offering was withdrawn (C-W) with
>   no evidence that money was raised.
> - Prefer the last progress update filed on or after the deadline. An update below 100 % filed
>   before the deadline is not a final outcome. Counts of securities, shares, units or investors
>   are not dollar amounts. Read amounts carefully: "$104, 973" is 104,973 dollars, "$102.100"
>   written with a dot as thousands separator is 102,100 dollars, and dates such as "08.15.2025"
>   are not amounts.
> - If the evidence does not allow a conclusion (for example no progress update and no
>   withdrawal; the date of an annual report alone is not enough), leave REVIEW_SUCCESS empty and
>   set CONFIDENCE to low. Never guess.
>
> Answer with a CSV only (no other text), with a header and exactly 100 rows, one per FILE_NUMBER
> in the file, columns: FILE_NUMBER, REVIEW_SUCCESS (1, 0 or empty), REVIEW_AMOUNT (USD raised if
> stated, else empty), EVIDENCE (at most 200 characters: which filing and the decisive words),
> CONFIDENCE (high, medium or low). Quote fields that contain commas.
