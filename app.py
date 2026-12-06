"""Four views of one monthly tourism forecast. Start with streamlit run app.py."""

import pandas as pd
import streamlit as st

from src.features import ROOT
from src.predict import explain, forecast, load


@st.cache_resource
def load_app_data():
    history, config, model, ridge = load()
    predictions = forecast(history, config, model, ridge)
    return history, config, model, predictions


@st.cache_data
def results(filename):
    return pd.read_csv(ROOT / 'results' / filename)


def show_overview(history, countries):
    st.subheader('Monthly arrivals in Sri Lanka')
    totals = history.groupby('date').arrivals.sum()
    last_month = totals.index.max()
    last_year = totals[totals.index.year == last_month.year - 1]
    this_year = totals[totals.index.year == last_month.year]
    previous, current, coverage = st.columns(3)
    previous.metric(f'{last_month.year - 1} arrivals', f'{last_year.sum():,}')
    current.metric(f'{last_month.year} Jan–{last_month:%b}', f'{this_year.sum():,}')
    coverage.metric('Months of history', len(totals))
    st.line_chart(totals.rename('National arrivals'))
    st.caption('The national series includes all recorded source markets. The latest year ends in November 2026.')
    st.subheader('Seasonality by source market')
    choices = st.multiselect('Markets', countries, default=countries[:3])
    if choices:
        recent = history[history.country.isin(choices) & (history.date >= '2023-01-01')]
        st.line_chart(recent.pivot(index='date', columns='country', values='arrivals'))


def show_forecast(history, config, model, predictions):
    st.subheader('One-month-ahead demand forecast')
    country = st.selectbox('Choose a source market', config['countries'])
    row = predictions[predictions.country == country]
    estimate = row.iloc[0]
    st.caption(f'Forecast for {estimate.date:%B %Y} using arrivals through {history.date.max():%B %Y}.')
    predicted, previous, seasonal = st.columns(3)
    change = f'{(estimate.forecast / estimate.lag12 - 1):+.1%} vs same month last year' if estimate.lag12 else None
    predicted.metric('Predicted arrivals', f'{estimate.forecast:,.0f}', change)
    previous.metric('Previous month', f'{estimate.lag1:,.0f}')
    seasonal.metric('Same month last year', f'{estimate.lag12:,.0f}')

    actual = history[history.country == country].set_index('date').arrivals.tail(24)
    chart = actual.rename('Actual').to_frame()
    chart.loc[actual.index[-1], 'Forecast'] = actual.iloc[-1]
    chart.loc[estimate.date, 'Forecast'] = estimate.forecast
    st.line_chart(chart)
    st.subheader('How the forecast was calculated')
    components = {config['cat_kind']: round(estimate.catboost)}
    if config['chosen_model'] == 'Hybrid CatBoost ensemble':
        weight = config['blend_weight']
        baseline = 'Growth-adjusted seasonal forecast' if config['blend_base'] == 'Seasonal growth' else config['blend_base']
        components[baseline] = round(estimate.baseline)
        st.caption(f"{weight:.0%} {config['cat_kind']} + {1 - weight:.0%} {baseline.lower()}.")
    components['Final forecast'] = round(estimate.forecast)
    st.table(pd.Series(components, name='Arrivals').rename_axis('Component').reset_index(), hide_index=True)
    with st.expander('What influenced the CatBoost estimate?'):
        contributions = explain(model, row).set_index('feature')['SHAP contribution']
        st.bar_chart(contributions)
        st.caption('SHAP measures feature contributions to the CatBoost output on its fitted target scale. For this release the scale is log arrivals.')
    st.caption('Unexpected travel disruptions can change demand. The forecast has no validated prediction interval.')


def show_markets(predictions):
    st.subheader(f'Source market forecasts for {predictions.date.iloc[0]:%B %Y}')
    ranking = predictions[['country', 'forecast', 'lag12']].sort_values('forecast', ascending=False).copy()
    ranking['YoY forecast %'] = (ranking.forecast / ranking.lag12.replace(0, float('nan')) - 1) * 100
    st.bar_chart(ranking.set_index('country').forecast)
    st.dataframe(ranking.round(1), hide_index=True)
    st.caption('The ranking covers the 20 largest source markets by 2023 arrivals. YoY compares the forecast with the same month last year.')
    st.download_button('Download market forecast CSV', ranking.to_csv(index=False), 'forecast.csv', 'text/csv')


def show_evaluation(config):
    selected = config['chosen_model']
    metrics = results('metrics.csv').set_index('model')
    score = metrics.loc[selected]
    st.subheader('Forecast evaluation')
    st.write(f'Validation-selected model: **{selected}**')
    validation, retrospective, error, fit = st.columns(4)
    validation.metric('2024–2025 validation WAPE', f'{score.validation_WAPE:.2f}%')
    retrospective.metric('2026 retrospective WAPE', f'{score.WAPE:.2f}%')
    error.metric('2026 MAE (arrivals)', f'{score.MAE:,.0f}')
    fit.metric('2026 R²', f'{score.R2:.3f}')
    st.caption('WAPE divides total absolute error by total actual arrivals. Lower values mean smaller errors. Large markets carry more weight.')
    comparison = metrics[['validation_WAPE', 'WAPE']].sort_values('validation_WAPE')
    comparison.columns = ['Validation WAPE (%)', 'Jan–Nov 2026 WAPE (%)']
    st.dataframe(comparison.round(2))
    with st.expander('Why this model?'):
        st.write('CatBoost learns interactions between market, season and recent arrivals. The seasonal component adjusts last year’s count using recent year-over-year growth. We compared their blended forecasts with seasonal rules and Ridge on later months.')
        st.write('The 50/50 blend had the lowest pooled WAPE in the two annual validation folds. Seasonal growth alone had lower WAPE in 2026. Earlier exploration had already examined 2026, so these scores are retrospective.')
        st.dataframe(metrics[['MAE', 'RMSE', 'R2']].round(3))
    test = results('test_predictions.csv')
    country = st.selectbox('Inspect a market', config['countries'])
    observed = test[test.country == country].set_index('date')
    country_scores = results('country_metrics.csv').set_index('country')
    st.metric(f'{country} WAPE (Jan–Nov 2026)', f"{country_scores.loc[country, 'WAPE']:.2f}%")
    st.line_chart(observed[['arrivals', selected, 'Seasonal growth']])
    st.caption('Each one-month forecast uses actual arrivals through the preceding month, assuming they were available then.')
    with st.expander('Market errors, hyperparameters and feature importance'):
        st.dataframe(country_scores.round(3))
        st.write('Selected CatBoost parameters')
        st.json(config['parameters'])
        st.dataframe(results('tuning.csv').round(3), hide_index=True)
        st.bar_chart(results('feature_importance.csv').set_index('feature')['importance'])


def main():
    st.set_page_config(page_title='LankaTour AI | Tourism demand', page_icon='🌴', layout='wide')
    history, config, model, predictions = load_app_data()
    st.title('LankaTour AI')
    st.caption('Sri Lanka tourism demand forecasting · CM3720')
    page = st.sidebar.radio('Explore', ['Tourism overview', 'Demand forecast', 'Market intelligence', 'Model evaluation'])
    st.sidebar.caption(f'Historical data through {history.date.max():%B %Y}.')
    if page == 'Tourism overview':
        show_overview(history, config['countries'])
    elif page == 'Demand forecast':
        show_forecast(history, config, model, predictions)
    elif page == 'Market intelligence':
        show_markets(predictions)
    else:
        show_evaluation(config)
    st.divider()
    st.markdown('Educational forecast · [Data from the Sri Lanka Tourism Development Authority](https://www.sltda.gov.lk/en/tourist-arrivals-from-all-countries)')


if __name__ == '__main__':
    main()
