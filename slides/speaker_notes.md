# Speaker notes: Predicting Repeat Permit Corrections (version 2)

Slides 1–17 are the talk; 18–20 are the appendix for questions.

## 1. Which Seattle permits will need repeat corrections?

Introduce the team and the question. Every Seattle building permit goes through plan review at SDCI, and most come back at least once. We set out to predict which ones will come back two or more times, using only what is known on the day the application is accepted. The little bar chart is the real distribution of review cycles, which we come back to on slide 3.

## 2. Repeat rounds of corrections are where permits stall

Task type: binary classification. Target = needs_corrections, 1 when a permit took 3 or more review cycles. We chose repeat corrections rather than any correction because nearly 90% of permits get at least one, so predicting “any” would tell nobody anything useful.

## 3. Each extra review cycle adds weeks of city review time

Left panel: most permits take 2 cycles. Everything in orange, 53% of permits, is our positive class. Right panel: median days under the city’s control, which excludes the time the applicant spends making corrections. Going from 2 to 3 cycles adds about 25 days, and each further cycle adds roughly 40 more.

## 4. Two public Seattle datasets, joined on permit number

The Plan Review data has one row per review task: one team, one cycle, one permit. We rolled it up to one row per permit and joined estimated project cost from Building Permits. Then we dropped permits whose review isn't finished and anything applied in the last 12 months of the data, because the permits finished so far in that window are the quick, easy ones. The data date is frozen at December 1, 2026, so rerunning the notebook on a newer download reproduces these numbers.

## 5. A target, two traps, and features known at intake

Contractor history has its own leakage guard: a contractor’s past permit only counts if its review had finished before this application was accepted, smoothed toward the citywide rate. Costs of $0 or less were set to missing and capped at the 99.5th percentile ($30.6M) before taking the log. The 7-day routing window is the INTAKE_DAYS setting in section 5.

## 6. New construction and new housing come back most often

Permit type alone separates the data sharply: 93% of new-construction permits need repeat corrections, against 11% of tenant improvements. Housing category tells the same story: middle housing (the new townhouse, rowhouse and ADU types) and multifamily are well above average. Pre-approved DADU plans sit near average, which suggests the standard plans help.

## 7. The city’s own routing at intake signals the risk early

These two features only exist in the Plan Review data, which is why recovering it through the API mattered. Each extra review team is another reviewer who can ask for corrections. The complexity rating is SDCI’s own judgment at intake, and Complex permits come back at a much higher rate. We count only teams assigned within 7 days of the application, so this is information the city has at intake.

## 8. Four classifiers, each judged against a naive baseline

We split permits three ways: 50% to fit the models, 30% to choose settings such as tree depth and the boosting learning rate, and 20% held back as a test set that no tuning step sees. Every number from here on is on the test set. Main metric: AUC, because it measures how well a model ranks risky permits above safe ones regardless of the cut-off, which is what a screening program needs. We also report accuracy, precision and recall at a 0.5 cut-off, and precision at the 20% screening cut-off on the business slide.

## 9. Logistic regression, random forest and boosting tie at the top

All four real models beat the baseline by about 20 points of accuracy and 0.3 of AUC. Gradient boosting was best on the validation set, so it is our pick, and on test it scores 0.817. But the bootstrap intervals overlap: logistic regression (0.812) and the random forest (0.813) are statistically tied with it. Only the single classification tree is clearly worse. That is why the web tool uses logistic regression: it gives up nothing measurable and it is interpretable and runs in a browser. Test numbers are a little lower than the validation numbers in version 1, which is what an honest held-out test usually shows.

## 10. Screen the riskiest 20%: 36% of cases caught, 95% real

This is the question SDCI actually faces: if staff can only pre-screen some applications, how many problem permits do they catch, and how many of the flags are wasted? Ranked by the model, the top fifth of applications holds 36% of all repeat-correction cases, and 95% of the permits flagged there really did need repeat corrections: about 19 in 20. So a pre-submittal check aimed at that fifth would almost never be wasted effort. All four models' gains curves sit on top of each other, which matches the tie on the results slide.

## 11. Model-aimed checks avoid about 245 review cycles a year

This is the business case. About 3,673 permits enter plan review each year. Suppose SDCI can give a pre-submittal check to one in five. If the model picks which ones, 95% of those checks land on permits that really would have needed repeat corrections, against 53% for a random pick. Seattle's own pilot of an AI pre-screening tool reported a 35% cut in correction cycles; if a check removes one cycle for 35% of the repeat cases it reaches, that's about 245 review cycles and 14,089 permit-days of delay avoided a year, 1.8 times what random checks achieve with the same staff time. The dollar figure is an illustration with an assumed cost of capital, not a measured cost. The range rows show the answer stays meaningful even if the check works less well than in the pilot.

## 12. Permit type and city routing matter most, then cost

Two independent views of the drivers. Left: permutation importance on the test set. We shuffle one original variable at a time and measure how much the model's AUC drops, which avoids the bias of the forest's built-in importance toward variables with many values, like cost and ZIP. Right: logistic regression odds ratios give direction; above 1 raises risk, below 1 lowers it. Permit type comes first, then how many review teams the city routes the permit to at intake, then cost and housing category. These are the traits applicants can prepare for and that intake staff could screen on.

## 13. The models hold up on new permits, and the drift is real

Left: a random split lets the model see the future during training. A real deployment trains on the past and scores new applications, so we tested exactly that. AUC drops by about 0.01 to 0.02. Right: the share needing repeat corrections fell to 45% in the newest year from 54% before. That could have been an artifact, because the newest permits have had only 12 months to finish and the slow ones are the repeat cases. So we applied the same 12-month limit to older years: it lowers them by only about 2 points, and the newest year is still about 7 points below. The process really has changed, which is why the web tool is recalibrated to the newest year.

## 14. Seattle Permit Precheck checks a draft before it is submitted

Section 16 of the notebook exports a simpler logistic regression that uses only fields a contractor knows when drafting, leaving out anything SDCI assigns at intake. It gives up some accuracy (test AUC 0.78 against 0.81 for the full logistic regression) because it cannot use the city's complexity rating or routing. Version 2 recalibrates its percentages to the newest year with Platt scaling, because the repeat rate has dropped. On 2,520 real permits filed after the training window, the average score went from 14 points too high to 8, and part of the remaining gap is that the slow, repeat-correction permits from that window haven't finished yet. The page checks itself against the notebook on load. Demo: permit 7125356-CN scores 68% and really took 4 review cycles.

## 15. Upload a PDF or Word application and see what's missing

This answers the obvious question from a contractor: can I just give it my application? Yes. Drop in the application form and the plan set as PDF or Word. The page reads the text in the browser, fills the form and scores it, then picks SDCI's official screening and submittal checklist for that kind of permit and looks for each item: site plan, sections, drainage plans, the King County sewer capacity form and so on. Conditional items use the rules on SDCI's checklist; for example drainage plans are required here because the project has 820 square feet of new plus replaced hard surface, over the 750 square foot threshold. Then it runs the mistakes SDCI publishes: a different address on one sheet, the address missing from two sheets, no Energy Code compliance path. Be clear about the limit: this is text matching, not a plan review. It finds what's there and what's labeled; it can't judge whether a design meets code. That is the same split cities draw with commercial tools: completeness checks are easy to automate, compliance checks are hard.

## 16. What we had to work around, and what we learned

The biggest obstacle was the empty Plan Review export. Our first run fell back to Building Permits only; switching to the API recovered the review tasks and lifted AUC from 0.80 to 0.83 in our first validation run. The routing data then brought a subtle leak: teams added late in review signal trouble. Restricting to teams assigned within 7 days cost about 0.01 of AUC, so the remaining signal is genuine. The last two rows are what version 2 taught us: a proper test set showed the model ranking was a tie, and building the tool exposed the drift and the inputs the city stopped publishing.

## 17. Repeat-correction risk is predictable from intake data alone

Wrap up against the business question: yes, intake information alone ranks permits well enough to target a pre-submittal check. Flags at a 20% screening rate are almost always right, and aiming checks that way saves about 245 review cycles and 14,000 permit-days a year under the pilot's effect size. The best models tie, so the simple, explainable one is a fine choice. Applicants can run the document check themselves before they submit. The process is drifting, so retrain and recalibrate every year. Close with the website demo, then take questions. The appendix has the cost curve, the review-time model, calibration and the contractor-history test.

## 18. Risk rises with project size, then levels off

Each point is one tenth of permits by estimated project value. Mention that the dip at the top end is a pattern we observed, not something we tested; the experienced-team explanation is a plausible reading. The non-linear shape is one reason we included tree-based models.

## 19. We can also estimate how long city review will take

Applicants care about how long, not just whether. This model uses the same predictors and the same train / validation / test split as the classifier. Days under city control excludes the time the applicant spends making corrections. The random forest is best on validation and on test: mean error 28.5 days against 50.1 for predicting the average, R² 0.60.

## 20. Chances match reality; contractor history adds nothing

Left: calibration. AUC only checks ranking; this checks the percentages. Each point is a tenth of test permits: if the model says 70%, about 70% of those permits really needed repeat corrections. All models sit close to the diagonal on the test set; the single tree is the noisiest. Right: contractor history, our most interesting engineered feature, barely moves AUC, because the contractor field is about 91% empty and only 2.4% of permits have a contractor with earlier finished reviews.
