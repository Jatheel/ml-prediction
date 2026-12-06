# LankaTour AI — Tourism Demand Forecasting and Market Intelligence

CM3720 Machine Learning — Continuous Assessment
Student: Jatheel MJM (235518P)

## 1. Problem statement
Tourism businesses in Sri Lanka need to anticipate future demand from international source markets. Seasonal variation and disruptions make demand difficult to estimate. This project develops a one-month-ahead forecasting prototype for 20 major source markets to support resource planning and market analysis. It does not predict individual travel decisions or official national totals.

## 2. Dataset and preparation
The dataset combines nine Sri Lanka Tourism Development Authority (SLTDA) annual workbooks covering January 2018–November 2026. After normalization, it contains 20,458 unique market-month observations across 205 source labels. The three fields are date, source market and arrivals. Repeated headers and total rows were removed; three split country labels were reconstructed in 2020, and 22 blank cells were resolved to zero using reported row totals. All 107 national monthly totals reconcile exactly. A separate data card and source-row audit document the process. The 20 modeled markets were selected by 2023 arrivals, before validation. Earlier historical records provide context and lag inputs; model fitting uses 2023 onward. The full dataset retains all markets.

## 3. Model and feature engineering
The supervised regression task uses lagged counts (1, 2, 3, 6 and 12 months), shifted rolling means and standard deviation, cyclic month encoding, prior market share and recent year-over-year growth. For a target month t, the growth-adjusted baseline is (lag12 + 1) × exp(growth3) − 1, where growth3 is the log ratio of the preceding three-month total to the corresponding three months one year earlier (with 1 added to each total). CatBoost can learn nonlinear interactions and use the source-market category. Four variants were tested: direct log-count, raw count, seasonal log-residual and growth-adjusted log-residual. Ridge and three naive/seasonal forecasts were comparisons. A weighted ensemble combines direct CatBoost and the growth-adjusted forecast. The selected model weights are 0.5 and 0.5. Depth, iterations, learning rate and L2 regularization were searched using 2024 and 2025 expanding chronological validation folds; selected component settings are depth 5, 200 iterations, learning rate 0.06 and L2 regularization 3. Blend weights of 0.25, 0.50 and 0.75 were compared using the pooled validation forecasts. Model selection minimizes WAPE, not the subsequent evaluation error.

## 4. Evaluation
The 2026 Jan–Nov retrospective one-step evaluation uses 220 market-months, with a model fitted on 720 observations from 2023–2025. Each prediction uses actual historical arrivals through the preceding month, assuming they have been published. The production model is refitted on 940 observations through November 2026. Prior exploratory work had already examined 2026, so it should not be described as an entirely untouched confirmatory holdout.

| Model | Validation WAPE % | 2026 WAPE % | 2026 R² |
|---|---:|---:|---:|
| Previous month | 26.62 | 27.79 | 0.898 |
| Seasonal naive | 24.83 | 21.37 | 0.929 |
| Seasonal growth | 20.30 | 15.96 | 0.958 |
| Ridge | 18.25 | 16.82 | 0.962 |
| Direct CatBoost | 21.54 | 19.71 | 0.914 |
| Residual CatBoost | 29.69 | 16.15 | 0.960 |
| Growth residual CatBoost | 25.67 | 15.40 | 0.960 |
| Count CatBoost | 21.43 | 18.30 | 0.936 |
| Hybrid ensemble | 17.98 | 16.28 | 0.949 |

The ensemble was selected using validation WAPE; 2026 MAE is 1,297 and RMSE 2,606 arrivals per market-month. Its 2026 WAPE is slightly worse than seasonal growth alone and growth-residual CatBoost. This is evidence of changing relationships between validation and evaluation periods, and demonstrates why strong baselines are needed. Pooled R² may mask weaker individual-market forecasts. SHAP explains only the CatBoost component on its log-count scale, not the whole ensemble or causal effects.

## 5. Application and deployment
The Streamlit prototype provides a historical overview, interactive country forecast, market rankings and evaluation comparisons. A saved CatBoost model is loaded for inference; the next supported month is December 2026. The app reports the two forecast components and their combination. Local release checks covered all four pages, all 20 saved forecasts and the CSV download. The application is publicly deployed on Streamlit Community Cloud using the `main` branch, `app.py` and Python 3.13 at https://lankatour.streamlit.app/.

## 6. Limitations and future improvements
The data has only 107 time periods, and cross-market observations are not independent. Unanticipated disruptions, flight capacity and other external variables are not modeled. Missing country rows were not assumed zero. Smaller markets are excluded from model training; no calibrated prediction interval is available. Future work should use fresh prospective data, release-aware backtests, external predictors available at prediction time, and market-specific error analysis.

## 7. Required links
- Public GitHub repository: https://github.com/Jatheel/ml-prediction
- Published processed dataset: https://github.com/Jatheel/ml-prediction/blob/23819b23f5c03df9874ab9028fb0d7105d645a98/data/processed/tourism_monthly.csv
- Public application: https://lankatour.streamlit.app/

## References and disclosure
- SLTDA, Tourist Arrivals from All Countries: https://www.sltda.gov.lk/en/tourist-arrivals-from-all-countries
- SLTDA terms: https://sltda.gov.lk/en/terms-of-use
- CatBoost documentation: https://catboost.ai/docs/
- Scikit-learn documentation: https://scikit-learn.org/stable/
- Streamlit documentation: https://docs.streamlit.io/
- CatBoost SHAP: https://catboost.ai/docs/en/concepts/shap-values
- AI assistance was used in preparing the application, verification checks and documentation.
