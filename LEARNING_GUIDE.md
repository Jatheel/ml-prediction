# LankaTour AI viva and demonstration guide

## Follow one observation through the project

| Lecturer's question | What to open | What happens there |
|---|---|---|
| Where did the target come from? | `src/prepare_data.py` and `data/DATA_CARD.md` | Nine SLTDA workbooks become one record per market and month. The target is the monthly arrival count. The audit reconciles all 107 national monthly totals. |
| What did the model know at forecast time? | `src/features.py` | Earlier observations become features. For December 2026, November 2026 is lag 1 and December 2025 is lag 12. The previous month's national total is used for market share. |
| How did you choose a model? | `src/train.py` and `results/metrics.csv` | Train through 2023 and validate on 2024, then train through 2024 and validate on 2025. Pool the errors from both folds to select the advanced model. |
| What is running in the demo? | `src/predict.py` and `models/config.json` | Load the fitted CatBoost model, construct the next month's inputs and combine the two estimates using the saved weight. |
| How is the app organized? | `app.py` | Overview shows observed history. Demand forecast explains one estimate. Market intelligence ranks the 20 forecasts. Model evaluation shows how comparable past forecasts performed. |

## Decisions to defend

- **One month and 20 markets.** A travel operator can use a near-term demand signal for planning. The one-month horizon allows every input to use observed history through the previous month, assuming it has been released. Ranking with 2023 arrivals fixed the markets before validation. They represented about 84% of 2023 arrivals.
- **Cleaning.** Missing market rows stay missing. Only 22 blank cells became zero after checking their row totals. A national sum catches lost or double-counted arrivals, but cannot detect every mislabeled country.
- **History and season.** Lag 12 anchors the same season last year. The growth feature compares the most recent three months with the same three months a year earlier. The sine and cosine month encodings place December close to January. In a separate four-fold direct CatBoost experiment, market and calendar alone scored 49.10% WAPE, adding lags scored 22.70%, and all features scored 20.89%.
- **Training window.** Production fits from 2023 onward to focus on recent demand. Earlier counts still supply lags. With fixed direct CatBoost on four validation folds, starting in 2020 scored 31.88%, starting in 2022 scored 20.32%, and starting in 2023 scored 20.89%. This supports investigating a 2022 start for the hybrid in future work.
- **CatBoost and baselines.** Ridge tests how far a linear combination of the features goes. Seasonal rules test whether a complex model adds value beyond repeated annual patterns. CatBoost handles the market category and learns interactions between features through boosted trees. The direct variant learns log(1 + arrivals), which compresses large counts, then converts estimates back to arrivals.
- **Tuning and selection.** Try six parameter combinations for each of four CatBoost target formulations. Test blends with Ridge or seasonal growth at 25%, 50% and 75% CatBoost. Choose by pooled validation WAPE. The 50/50 direct CatBoost and seasonal-growth hybrid scored 17.98%, versus 18.25% for Ridge, 20.30% for seasonal growth and 21.54% for direct CatBoost. The selected tree depth was 5, with 200 iterations, learning rate 0.06 and L2 regularization 3.
- **Metrics.** WAPE is 100 times the sum of absolute errors divided by the sum of actual arrivals. MAE expresses the typical size of an error as a mean count. RMSE gives extra weight to large misses. Large markets influence pooled WAPE, so inspect country-level error as well. Pooled R² of 0.949 describes variation explained.
- **Evaluation and inference.** Fit on 720 market-months through 2025 and evaluate 220 rolling one-month predictions in Jan–Nov 2026. Each prediction has the previous month's actual history. Earlier experiments had inspected 2026. The hybrid scored 16.28% WAPE and seasonal growth alone scored 15.96%. Refit the selected model on all 940 eligible observations for the December forecast.
- **Exploratory models.** A three-way blend scored 17.36% against 17.82% for the reference hybrid on four six-month folds. Those scores come from a different refitting schedule. The saved production model is the two-component hybrid.
- **Limitations.** SHAP explains only the CatBoost component on the log-count scale. Surprises such as sudden flight cancellations are outside the inputs. Country arrivals provide a demand signal but do not directly measure hotel occupancy. Record the forecast before the December actuals are released for a prospective check.

## Five-minute presentation

Use the six slides in order and reserve the final 20 seconds for loading or questions.

| Time | Slide | What to demonstrate |
|---|---|---|
| 0:00–0:25 | Problem | A Sri Lankan tourism operator needs a demand signal for each source market next month. |
| 0:25–1:05 | Data | Describe one row, show the historical dip, and explain how you checked the 107 monthly totals. |
| 1:05–1:55 | Features and model | Use India's lag 1 of 68,096 and lag 12 of 56,715. Explain how the seasonal and tree estimates complement each other. |
| 1:55–2:40 | Results | Explain the 17.98% validation choice and the seasonal baseline's stronger 2026 score. |
| 2:40–4:10 | Live app | Select India on Demand forecast. The unrounded average of about 57,020 and 69,273 gives 63,147. Switch to Poland, then inspect Poland on Model evaluation. Its 45.52% WAPE shows why country-level performance matters. |
| 4:10–4:40 | Limitations | Explain the previous-month publication assumption and the value of checking December once actuals arrive. |

Before presenting, put your name and index on the slides, add the verified public app URL and open it in a signed-out browser. Rehearse aloud with the same public app used for marking.
