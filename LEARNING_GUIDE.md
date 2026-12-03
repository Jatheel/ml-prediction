# Build and verify in stages

1. Open your existing public Git repository in VS Code. Copy this scaffold into it (do not replace `.git/`). Keep original raw workbooks locally under `data/raw/`.
2. Set up the virtual environment and dependencies using README. Run `python -m src.prepare_data` with your virtual environment Python. Inspect the output CSV and audit totals. Explain why totals are validated. Review the public dataset reuse terms before staging files.
3. Read `src/features.py`. Pick India and manually calculate lag1, lag12 and recent growth for a month. All features are shifted; do not use current-month counts as inputs.
4. Read `src/train.py`. Run it. Compare `results/metrics.csv`, `results/tuning.csv` and `results/country_metrics.csv`. Explain the difference between validation and test. The selected ensemble improves validation WAPE over its components, but does not beat every baseline on 2026. Do not cherry-pick a different winner using 2026 scores.
5. Run `python -m src.predict`. Verify one forecast matches `results/next_forecast.csv`. Explain the 50/50 forecast blend and why it is not a national forecast.
6. Run the Streamlit app locally. Test all four pages and change the selected country. Understand SHAP is only for the CatBoost component on its log target scale.
7. Commit genuine changes after each milestone that you review, reproduce or implement. Do not create fake timestamps or artificial history. Use `git status` and selective staging. Do not upload secrets or raw workbooks without permission.
8. Publish the dataset if permitted, deploy the app, fill all URLs in README and your report, verify access when signed out, then prepare the ZIP and PDF slides. Review the report and presentation drafts in your own words.
