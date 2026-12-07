# Seattle Permit Precheck (version 2)

Checks a Seattle building permit application before it is submitted. Upload the application form and plan set (PDF or Word) and the page fills in the form, checks the documents against SDCI's screening and submittal checklist and the mistakes SDCI publishes, and scores how likely the permit is to need **repeat corrections** (3 or more plan-review cycles). It also lists the city review teams the project will likely face.

Version 2 keeps the same question, data and tool as version 1 and fixes the methodological gaps found in review. `CHANGES.md` lists every change and why.

**Live site (version 1):** `https://raiveer.github.io/seattle-permit-precheck/`. Push this folder to the same repository to publish version 2.

Team project for MSIS Data Analytics. Data: City of Seattle open data, [Plan Review (tqk8-y2z5)](https://data.seattle.gov/d/tqk8-y2z5) and [Building Permits (76t5-zqzr)](https://data.seattle.gov/d/76t5-zqzr).

## What's in this folder

| Path | What it is |
|---|---|
| `index.html` | The whole website, one self-contained file. The model and sample permits are embedded, so no build step is needed. |
| `permit_model.json` | The recalibrated logistic regression the site uses, exported by section 16 of the notebook. |
| `sample_permits.json` | 10 real permits filed after the training window. |
| `samples/Sample_Application_DADU.docx`, `samples/Sample_Plan_Set_DADU.pdf` | A **fictional** DADU application and plan set with planted gaps, for demoing the document check. |
| `notebook/seattle_permit_corrections.ipynb` | The full analysis, executed with outputs. |
| `notebook/retrain_model.py` | The notebook as a plain script; produces the same `permit_model.json`. |
| `notebook/data_manifest.json` | Row counts and MD5 checksums of the two CSVs this run used. |
| `slides/Predicting_Repeat_Permit_Corrections.pptx` / `.pdf` | The deck: 17 slides for the talk plus 3 appendix slides, with speaker notes. |
| `slides/speaker_notes.md` | Speaker notes for each slide. |
| `tests/live_data_test.js` | End-to-end test against live city data. |
| `tests/document_check_test.py` | End-to-end test of the document check on the sample files. |
| `requirements.txt` | Package versions used for the version 2 run. |
| `CHANGES.md` | What changed from version 1 and why. |

## Results at a glance (test set, 5,218 permits no tuning step saw)

| | |
|---|---|
| Permits modeled | 26,085 (applied May 2018 to Dec 2025, review finished, data frozen at Dec 1, 2026) |
| Split | 50% train / 30% validation / 20% test |
| Share needing repeat corrections | 53.0% |
| Best classifier (chosen on validation) | Gradient boosting, test AUC **0.817** (95% CI 0.806–0.827) |
| Other models | Logistic regression 0.812, random forest 0.813 (statistical tie), classification tree 0.794, baseline 0.500 |
| Screening the riskiest 20% | catches 36% of repeat-correction cases; **95% of flagged permits are real** |
| Trained on the past, tested on the newest year | AUC 0.80 |
| Drift check | Newest-year repeat rate 45% vs. about 53% for older years under the same 12-month limit: the drop is real |
| Web model (contractor-known fields only) | Test AUC 0.78; AUC 0.74 on 2,520 permits filed after training; recalibrated to the newest year |
| Business value (section 13c) | Checking the model's riskiest 20% (about 735 permits a year) avoids about **245 review cycles and 14,000 permit-days of delay a year**, 1.8× a random 20%, if a check removes a cycle for 35% of repeat cases (the cut Seattle reported from its 2025 CivCheck pilot) |

## Document check

**Upload PDF / Word** (or drop files on the page) reads the documents in the browser with pdf.js and mammoth, loaded from cdnjs; nothing is uploaded anywhere. It then:

1. **Fills the form** from labeled lines ("Site address:", "Permit type:", "Zoning:"…), fillable PDF form fields, and patterns in the text, and shows where each value came from.
2. **Picks SDCI's screening and submittal checklist** for the permit class and type (new single-family/duplex, single-family addition/alteration, small multifamily, new multifamily/commercial, commercial tenant improvement) and looks for each item in the documents. Conditional items use the checklist's own rules, such as drainage plans at 750 sq ft of new plus replaced hard surface and a drainage report at 5,000 sq ft.
3. **Runs the mistakes SDCI publishes**: one consistent address on every sheet, Energy Code compliance path on the drawings, zoning analysis and FAR backup for multifamily, kitchen hood worksheet in the plan set, and more, each linked to its SDCI source.

It is text matching, not a plan review: it finds documents and labels, it can't judge whether a design meets code. Scanned drawings without a text layer need OCR first. Sources: SDCI screening and submittal checklists (seattle.gov/sdci forms) and *Top Mistakes We See for Multifamily Building Permits*.

## Deploy on GitHub Pages

Copy everything in this folder (including `.nojekyll`) over the files in the `seattle-permit-precheck` repository and push to `main`:

```bash
git add .
git commit -m "Version 2: test set, boosting, bootstrap CIs, recalibrated web model"
git push
```

Pages redeploys automatically in a minute or two.

## Running it locally

Open `index.html` in any browser. The permit-number look-up calls `https://data.seattle.gov/resource/76t5-zqzr.json` from the browser, so it needs an internet connection.

## Retraining the model

```bash
pip install -r requirements.txt
cd notebook
python retrain_model.py
```

With no CSV paths set, the script downloads both datasets from the SODA API (50,000 rows per request, no key needed). To reuse saved files, set `PLAN_REVIEW_PATH` and `BUILDING_PERMITS_PATH`. `DATA_END` in section 5 freezes the data date at 2026-12-01; move it forward to retrain on newer data. The script writes `permit_model.json`; copy it to the folder root and paste the same JSON into the `MODEL_DEFAULT` constant in `index.html`, or load it on the page with **Load model file**.

## Limitations

- The scores are statistical estimates from past permits, not a review of the plans themselves.
- The model only learns from permits whose review has finished.
- The contractor field is empty for about 91% of permits.
- The city's open data stopped publishing zoning and dwelling unit type for permits filed after mid-2025.
- The repeat-correction rate is shifting: 45% in the newest year, against 54% before. Retrain and recalibrate at least once a year.
