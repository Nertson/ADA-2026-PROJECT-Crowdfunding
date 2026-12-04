# Pre-registration of the extended analysis

Written on 4 December 2026, **before** any of the variables or targets below was computed or
evaluated. The date of the commit that adds this file is the proof. The test set (campaigns
filed from 1 January 2022) has already been used for the main analysis in `05_models`; this
document fixes in advance what the extension adds and how it is judged, so that the extension
does not add over-fitting to the test set.

## 1. Rules

1. **All choices are made by cross-validation on the training period** (campaigns filed before
   1 January 2022, `TimeSeriesSplit(4)`, ROC-AUC), never on the test set: whether a new variable
   group is kept, which model is preferred, and every hyper-parameter.
2. **The test set is evaluated once** for the extended analysis, after this file and the code are
   committed, in a separate notebook (`06_extended`). Its results are reported whatever they are.
3. **The main analysis of `05_models` stays the reference.** The paper reports both: the main
   model and the extended model, with this document cited.
4. **Variables follow the same rules as before**: known when the initial Form C is filed, coded
   from campaigns before 2022 when a choice of levels is needed, no calendar variable that a time
   split cannot identify.

## 2. New explanatory variables

All come from tables of the SEC Crowdfunding Offerings Data Sets already downloaded by
`src/download.py` (public domain), read for the initial Form C of each campaign.

| Group | Variable | Definition |
|---|---|---|
| Team | `N_SIGNERS` | Number of persons signing the Form C (`FORM_C_SIGNATURE`) |
| Team | `HAS_CFO` | A signer's title contains "CFO", "chief financial", "finance" or "treasurer" |
| Balance-sheet growth | `ASSET_GROWTH`, `CASH_GROWTH`, `DEBT_GROWTH` | Symmetric growth (as `REVENUE_GROWTH`) between the prior and the most recent fiscal year of total assets, cash, and short- plus long-term debt |
| Reach | `N_JURISDICTIONS` | Number of jurisdictions where the offering is made (`FORM_C_ISSUER_JURISDICTIONS`) |
| Location | `VC_HUB` | Issuer address in one of the three largest U.S. venture-capital hubs, fixed here: San Francisco Bay Area (CA cities San Francisco, Oakland, Berkeley, San Jose, Palo Alto, Mountain View, Menlo Park, Redwood City, San Mateo, Sunnyvale, Santa Clara, Cupertino, Emeryville, South San Francisco), New York City (NY: New York, Brooklyn, Queens, Bronx, Staten Island, Long Island City), Boston area (MA: Boston, Cambridge, Somerville) |
| Sector | `SECTOR` | SEC SIC code of the issuer, grouped into its SIC division, from EDGAR's `submissions` files. **Included only if at least 70 % of a random sample of 50 issuers has a SIC code**; otherwise the group is dropped and this is reported. |

Not used, and why:
- *Co-issuer present*: co-issuers (crowdfunding vehicles) exist only from 2021, so the variable is
  a period marker, like `CAP_5M`.
- *"Implied valuation" = price × number of securities offered*: this product equals the offering
  target (median ratio 1.00 in the data), not a valuation; the number of shares outstanding is
  not in the data.
- *Text of the pitch* (offering memorandum): see section 5.

## 3. New targets

| Target | Definition | Role |
|---|---|---|
| `Y_FORMD_1M` | A Form D (type `D`) by the same CIK within 24 months after the deadline, whose offering reports at least \$1,000,000 sold (`TOTALAMOUNTSOLD`, largest value over the notice and its amendments with the same Form D file number filed within the 24-month window) | Robustness: a larger, more clearly institutional raise |
| `Y_INSTITUTIONAL` | `Y_FORMD`, or within the same window a Regulation A offering statement (`1-A`), a registration statement (`S-1`, `F-1`) or a registration under the Exchange Act (`10-12B`, `10-12G`) by the same CIK, from EDGAR's `submissions` files | Robustness: institutional capital beyond Form D |
| `Y_FORMD_NAME` | `Y_FORMD`, or a Form D within the window by another CIK whose entity name or previous name (Form D `ISSUERS` table) equals the issuer's name after normalisation (case, punctuation, legal suffixes such as Inc., LLC, Corp.) and whose state matches | Robustness: issuers that changed CIK (for example after re-incorporating) |

The descriptive part of the paper also reports the distribution of the amounts sold in the
follow-on Form Ds.

## 4. Analyses

1. **Feature groups, judged in cross-validation.** For the logistic regression and the random
   forest, the cross-validated ROC-AUC of the main feature set is compared with the main set plus
   each new group, and plus all groups. A group is kept in the "extended model" if it raises the
   cross-validated ROC-AUC of either model by at least 0.005; the list of kept groups is printed
   before the test cell.
2. **One test evaluation** of the extended model (logistic regression and random forest, tuned as
   in `05_models`) on the main target, with the issuer bootstrap and the paired difference with the
   main model.
3. **The three new targets**, with the main feature set and the extended one, same models, same
   split: one test evaluation each.
4. **Human validation of the success target**: a proportional random sample of 100 classified
   offerings (drawn with a fixed seed) is checked by hand on EDGAR by the author, blind to the
   parser's labels; the error rate is reported with its exact confidence interval.

## 5. Text of the pitch: not in this extension

The business description is not in the structured data: it sits in the offering-memorandum
exhibits of each Form C (mostly PDF, formats that differ by platform). Using it would mean
downloading and parsing about 11,000 documents (tens of gigabytes), which anyone re-running the
project would also have to do, for a gain that is uncertain for the Form D target. It may be
tried later as a separate pilot on a random sample, declared as such; it is not part of the
analysis fixed here.
