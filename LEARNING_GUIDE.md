# LankaTour AI viva and demonstration guide

## Assessment review

| CM3720 requirement | Evidence and finding |
|---|---|
| Sri Lankan dataset and publication | Nine SLTDA workbooks supply 20,458 market-months. The public repository hosts the processed CSV, and the data card defines each field, coverage and limitations. Redistribution permission remains unconfirmed. |
| Advanced model and comparison | Four CatBoost formulations and a weighted ensemble extend the lecture models. Ridge and seasonal forecasts provide comparisons. The tuning table records all 24 configurations. |
| Interactive prediction | Selecting a market displays its next-month estimate, historical comparison and component values. The market table exports all 20 forecasts. |
| Evaluation | Two chronological validation folds determine the model choice. January?November 2026 provides a retrospective evaluation with market-level errors. |
| Repository and hand-in | The repository contains preparation, training and inference code, pinned dependencies, the short report, six-slide PDF and source ZIP. The README links the dataset and explains setup. Git history records the stages of development. |
| Deployment and presentation | Public hosting, a signed-out prediction check and the live URL in the README, report and slide 5 remain for the deployment owner. Show the running app during the five-minute presentation. |

## How the lecture material applies

The preprocessing lab motivates checking missing values and duplicate keys before fitting. Here a blank count becomes zero only when the source row total supports it. The linear regression and gradient descent materials introduce prediction error and fitted coefficients. Ridge supplies a regularized linear benchmark, with its scaler fitted inside each training fold.

The decision-tree, random-forest and gradient-boosting materials distinguish individual trees, averaging trees and sequentially fitting trees to reduce loss. CatBoost applies boosting to market and lag features. The final ensemble averages its count estimate with an independently calculated seasonal-growth estimate. That second component gives a travel operator an interpretable reference for the same month last year.

The evaluation lecture distinguishes regression errors from classification metrics. Arrivals are counts, so MAE measures errors in arrivals and RMSE gives larger misses extra weight. WAPE summarizes error relative to demand volume. The logistic regression and SVM classification labs address class labels. A confusion matrix or classification accuracy would require inventing demand categories and would discard the size of a forecasting error.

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

Present the six slides in order. Open the public app in a second tab before the timer starts.

| Time | Slide | What to demonstrate |
|---|---|---|
| 0:00–0:25 | Problem | A Sri Lankan tourism operator needs a demand signal for each source market next month. |
| 0:25–1:05 | Data | Describe one row, show the historical dip, and explain how you checked the 107 monthly totals. |
| 1:05–1:55 | Features and model | Use India's lag 1 of 68,096 and lag 12 of 56,715. Explain how the seasonal and tree estimates complement each other. |
| 1:55–2:40 | Results | Explain the 17.98% validation choice and the seasonal baseline's stronger 2026 score. |
| 2:40–3:50 | Forecast example | Switch from slide 5 to the live app, choose India and show the December estimate. Switch to Poland to demonstrate that the input changes the result, then return to slide 6. |
| 3:50–4:40 | Limitations | Explain the previous-month publication assumption and how to check December once actuals arrive. Leave 20 seconds to finish and switch tabs. |

## Three-minute online Q&A and live demo

Before the online session, open the verified public app signed out, wake it if prompted, and confirm screen sharing includes the app tab. Keep the URL ready to paste into the meeting chat. [Deployment and signed-out checks](README.md#deploy)

- **First 45 seconds when invited to demo.** Show the public URL and choose India on Demand forecast. The December forecast is 63,147 arrivals. Point out the CatBoost estimate of about 57,020 and seasonal-growth estimate of about 69,273. The app averages the unrounded values.
- **Next 30 seconds.** Switch the market to Poland. The forecast changes to 4,478. If asked about reliability, open Model evaluation, select Poland again, and show its 45.52% WAPE.
- **Remaining time.** Follow the lecturer's questions. For model choice, explain that the hybrid achieved 17.98% validation WAPE versus 18.25% for Ridge and 20.30% for seasonal growth. For deployment, explain that Streamlit loads the trained model on the cloud server and computes the forecasts there. The browser displays the selected market.
