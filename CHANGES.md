# What changed in version 2

Version 1 (folder `seattle-permit-precheck`) is untouched. Every change below answers a point from the project review. All numbers come from rerunning the notebook on data downloaded 2026-12-05 (350,076 review tasks, 194,640 permits), with the data date frozen at 2026-12-01.

## Analysis (notebook and `retrain_model.py`)

| Change | Why | Where |
|---|---|---|
| 50 / 30 / 20 train / validation / test split | Version 1 tuned tree depth on the same validation set it reported. Now settings are tuned on validation and every reported number is on a test set no tuning step saw. | Sections 7, 8, 12 |
| Gradient boosting added as a fourth classifier (learning rate and leaf count tuned on validation) | Broader comparison of data mining methods | Section 8 |
| 95% bootstrap intervals for each AUC, plus paired differences | Version 1 called the random forest "best" on a 0.003 AUC gap. The intervals show logistic regression, random forest and boosting tie. | Section 9 |
| Precision and recall at a capacity cut-off (top 10–40%) | The business case is screening the riskiest 20%, not a 0.5 cut-off. Top 20% precision is 95%. | Section 9, lift |
| Calibration curve and Brier score | Checks that predicted percentages match reality, not just the ranking | Section 9 |
| Permutation importance on the test set | Replaces impurity importance, which favors many-valued variables | Section 10 |
| Contractor ablation shown to 4 decimals | Version 1 printed "+0.000" and "-0.0" | Section 11 |
| Drift check (section 13b) | Tests whether the newest year's lower repeat rate is censoring or real. Older years drop only about 2 points under the same 12-month limit; the newest year is about 7 points lower still, so the drift is real. | Section 13b |
| Frozen data date `DATA_END = 2026-12-01` and `data_manifest.json` | Version 1 used "today", so every rerun changed the numbers | Sections 3, 5 |
| CSV paths can come from environment variables | Lets the script reuse saved downloads | Section 3 |
| Conclusions rewritten from the test-set results | Keeps notebook, deck and README consistent | Section 15 |

## Version 1 vs. version 2 headline numbers

| Measure | Version 1 (validation) | Version 2 (test) |
|---|---|---|
| Best AUC | 0.827, random forest | 0.817, gradient boosting (95% CI 0.806–0.827) |
| Logistic regression AUC | 0.824 | 0.812 |
| Top 20% screened | 36% of cases caught | 36% caught, 95% precision |
| Newest-year AUC | 0.80 | 0.80 |
| Review-time MAE | 29.1 days | 28.5 days |
| Web model AUC | 0.79 (validation) | 0.78 (test) |

Test numbers are slightly lower than version 1's validation numbers. That is expected: the test set was never used for any choice.

## Website (`index.html`, `permit_model.json`)

- The web model is recalibrated with Platt scaling, fitted on newest-year permits in the validation set and checked on newest-year permits in the test set. On 2,520 real permits filed after training, the average score is now 8 points above the actual rate, down from 14; ranking (AUC 0.74) is unchanged.
- The model file carries the calibration (`model.calibration`), and the page applies it to the score and the drivers. Older model files without it still load and score as before.
- The meter's dashed line shows the newest year's repeat rate (45%).
- The "About the model" panel reports test AUC, the calibration period and a note that the city stopped publishing zoning and dwelling unit type in mid-2025.
- The page's built-in self-test passes against the new notebook export (5/5).

## Deck (`slides/`)

- 15 slides for the talk plus 3 appendix slides (was 17 in the talk).
- Methods: the three-way split and gradient boosting.
- Results: test-set table with 95% intervals; title now says the top models tie.
- Business view: new chart with precision at each screening level.
- Drivers: permutation importance; odds-ratio axis labeled (0.25× to 4×).
- "Does it hold up?": gradient boosting added; contractor history replaced by the drift check.
- Tool slide: recalibrated model, readable screenshot of the score panel.
- Obstacles slide now has a Lessons column.
- Conclusions updated; cost curve, review-time model, calibration and contractor history moved to the appendix.
- Speaker notes updated on every changed slide.

# Round 2: document check and business value

## Website
- **Upload PDF / Word.** New button (and drag-and-drop) reads application forms and plan sets in the browser, fills the form, and shows where each value came from.
- **SDCI submittal checklist.** Picks SDCI's official screening and submittal checklist for the permit type (5 checklists encoded) and marks each item Found, Missing, or "if it applies", with the checklist's own triggers (hard-surface thresholds, new dwelling units, ADUs, kitchen hoods, mechanical permits, ECA sites).
- **Mistakes SDCI publishes.** Address consistency and presence on every drawing sheet, Energy Code compliance path, zoning analysis and FAR backup (multifamily/commercial), kitchen hood worksheet, geotech and drawing-consistency reminders, each linked to its SDCI source.
- Sample fictional DADU application (Word) and plan set (PDF) in `samples/`, and `tests/document_check_test.py`.

## Analysis
- **Section 13c, business value.** About 3,670 permits enter plan review a year. Checking the model's riskiest 20% reaches 700 repeat-correction permits a year against 389 for a random 20%. If a check removes one cycle for 35% of those (the cut Seattle reported from its 2025 CivCheck pilot; 20% and 50% shown for range), that avoids about 245 review cycles and 14,089 permit-days a year. One extra cycle adds a median 58 days. Illustrative carrying cost at an assumed 7% cost of capital on the median flagged project ($565,032): about $1.5M a year.
- Conclusions (section 15) and the results summary (section 14) include the business case.

## Deck
- New slide 11, **Business value**, and slide 15, **Document check**; the tool slide and conclusions updated. 17 talk slides plus 3 appendix slides.
