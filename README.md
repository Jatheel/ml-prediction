# LankaTour AI

Sri Lankan tourism demand forecasting and source-market intelligence — CM3720 individual assessment.

## Problem
Tourism businesses need to anticipate how demand differs across international markets and seasons. This educational prototype forecasts one month ahead for 20 major source markets selected using 2023 arrivals. It is not an official forecast.

## Dataset
Source: [SLTDA tourist arrivals from all countries](https://www.sltda.gov.lk/en/tourist-arrivals-from-all-countries), nine annual workbooks (2018–November 2026). Local dataset: `data/processed/tourism_monthly.csv`. See [data card](data/DATA_CARD.md) for schema, provenance, checks and limitations.

[Processed dataset at the assessed revision](https://github.com/Jatheel/ml-prediction/blob/23819b23f5c03df9874ab9028fb0d7105d645a98/data/processed/tourism_monthly.csv).

**Public deployment status:** Pending. The app has been tested locally from an export of the release.

## Run locally (Python 3.13 recommended)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
On macOS/Linux, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

## Reproduce training
Place all nine original workbooks under `data/raw/` with their original filenames. Raw files are not part of the source archive; obtain them from the original source or your local copies.
```powershell
.\.venv\Scripts\python.exe -m src.prepare_data
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.predict
```
The scripts write the cleaned dataset, source audit, training metrics and saved production models. Run them from repository root.

## Methodology
- Normalize names, repair 2020 split rows, fill only blanks reconciled against annual row totals, reconcile all 107 national monthly totals.
- Use previous observations, lagged rolling statistics, cyclic month encoding, prior market share and recent year-over-year growth. No current-month arrivals are used as features.
- Fit on 2023 onward, use expanding 2024 and 2025 validation folds, select by pooled WAPE. 2026 Jan–Nov is a retrospective one-step evaluation using observed prior months. It was already inspected in earlier exploratory work, so results are not fully untouched confirmatory results.
- Compare previous-month and seasonal naive, growth-adjusted seasonal, Ridge, four CatBoost formulations, and a hybrid. Tune depth, iterations, learning rate, L2 regularization and blend weights. Select 50% direct CatBoost + 50% seasonal growth based on validation WAPE.
- Refit the selected components on 2023–November 2026 for December 2026 inference.

## Results
See `results/metrics.csv`. Selected hybrid: validation WAPE 17.98%; 2026 WAPE 16.28%, R² 0.949, MAE 1,297, RMSE 2,606. Seasonal growth alone has lower 2026 WAPE (15.96%); growth-residual CatBoost has 15.40%. Do not claim the selected model wins every comparison. The model is selected based on validation, not test scores.

## Deploy

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and connect the GitHub account that can access `Jatheel/ml-prediction`. Select the `Jatheel` workspace.
2. Click **Create app**, then **Yup, I have an app**. Choose **Paste GitHub URL** and paste `https://github.com/Jatheel/ml-prediction/blob/main/app.py`. Check the branch is `main` and the file path is `app.py`.
3. Open **Advanced settings**, choose Python **3.13**, leave **Secrets** empty, and click **Save**. Click **Deploy**. The cloud installs the root requirements and loads the saved CatBoost model for inference. [Official deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
4. When the overview appears, copy the generated `streamlit.app` URL. Open it in a private browser window. If it asks for a login, use **App settings → Sharing → Who can view this app** to enable public access and repeat the test. [Sharing settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)
5. If startup fails, open **Manage app** and read the first error in the cloud logs. For a missing model or CSV, check the case-sensitive path on GitHub's `main` branch. For a package installation error, check the Python version and the package named in the log. [Cloud logs](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)

A clean checkout must include the processed CSV, `models/config.json`, `models/forecast.cbm`, and the metrics, test predictions, country metrics, tuning and feature importance CSVs under `results/`. Training saves a Ridge model only when the selected ensemble uses Ridge.

After hosting, open the app signed out. Select India on Demand forecast (63,147), select Poland on Model evaluation (45.52% WAPE), and download the 20-market CSV on Market intelligence. Put the verified URL in this README, the report and slide 5. [Viva guide and timed walkthrough](LEARNING_GUIDE.md)

## Assessment files

- [Short report (PDF)](docs/LankaTourAI-report.pdf) and [editable report](docs/REPORT_DRAFT.md)
- [Five-minute presentation (PDF)](docs/presentation_draft.pdf)
- [Runnable source ZIP](docs/LankaTourAI-source.zip)
- [Assessment review, lecture connections and live demonstration](LEARNING_GUIDE.md#assessment-review)

After adding the live URL to the submission materials, commit those edits and refresh the source ZIP with `git archive --format=zip --output=docs/LankaTourAI-source.zip HEAD`. Commit the refreshed ZIP. The archive excludes its own file.

## References and disclosure
- Sri Lanka Tourism Development Authority: https://www.sltda.gov.lk/en/tourist-arrivals-from-all-countries
- SLTDA terms: https://sltda.gov.lk/en/terms-of-use
- CatBoost: https://catboost.ai/docs/
- Scikit-learn: https://scikit-learn.org/stable/
- Streamlit: https://docs.streamlit.io/
- SHAP values in CatBoost: https://catboost.ai/docs/en/concepts/shap-values

This scaffold was developed with AI assistance. Review, reproduce and adapt the work yourself, cite the assistance according to your lecturer's rules and do not claim unverified deployment or results.
