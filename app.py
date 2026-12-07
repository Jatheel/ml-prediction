"""Four views of one monthly tourism forecast. Start with streamlit run app.py."""

import altair as alt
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


def metric_card(column, key, label, value, delta=None):
    card = column.container(border=True, key=f'card_{key}')
    card.metric(label, value, delta)


def show_overview(history, countries):
    totals = history.groupby('date').arrivals.sum()
    last_month = totals.index.max()
    last_year = totals[totals.index.year == last_month.year - 1]
    this_year = totals[totals.index.year == last_month.year]
    st.caption(f'Sri Lanka · Monthly arrivals through {last_month:%B %Y}')
    previous, current, coverage = st.columns(3)
    metric_card(previous, 'prior_year', f'Arrivals · {last_year.index.min():%b}–{last_year.index.max():%b %Y}', f'{last_year.sum():,}')
    metric_card(current, 'current_year', f'Arrivals · {this_year.index.min():%b}–{last_month:%b %Y}', f'{this_year.sum():,}')
    metric_card(coverage, 'coverage', 'Months of history', len(totals))
    st.subheader('National arrivals')
    st.line_chart(totals.rename('Arrivals'), x_label='Month', alt='Monthly arrivals from all recorded source markets in Sri Lanka.')
    st.subheader('Seasonality by source market')
    choices = st.multiselect('Markets', countries, default=countries[:3])
    if choices:
        recent = history[history.country.isin(choices) & (history.date >= '2023-01-01')]
        st.line_chart(recent.pivot(index='date', columns='country', values='arrivals'),
                      x_label='Month', y_label='Arrivals', alt='Monthly arrivals since January 2023 for the selected markets.')


def show_forecast(history, config, model, predictions):
    st.caption(f'Forecast for {predictions.date.iloc[0]:%B %Y} · Recorded arrivals through {history.date.max():%B %Y}')
    country = st.selectbox('Source market', config['countries'], width=360)
    row = predictions[predictions.country == country]
    estimate = row.iloc[0]
    predicted, previous, seasonal = st.columns(3)
    change = f'{(estimate.forecast / estimate.lag12 - 1):+.1%} vs same month last year' if estimate.lag12 else None
    metric_card(predicted, 'forecast', 'Predicted arrivals', f'{estimate.forecast:,.0f}', change)
    metric_card(previous, 'previous', 'Previous month', f'{estimate.lag1:,.0f}')
    metric_card(seasonal, 'seasonal', 'Same month last year', f'{estimate.lag12:,.0f}')

    actual = history[history.country == country].set_index('date').arrivals.tail(24)
    chart = actual.rename('Actual').to_frame()
    chart.loc[actual.index[-1], 'Forecast'] = actual.iloc[-1]
    chart.loc[estimate.date, 'Forecast'] = estimate.forecast
    st.subheader(f'Monthly arrivals · {country}')
    series = alt.Chart(chart.reset_index()).encode(
        x=alt.X('date:T', title='Month', axis=alt.Axis(format='%b %y', tickCount=6))
    )
    recorded = series.mark_line(color='#476276').encode(
        y=alt.Y('Actual:Q', title='Arrivals'),
        tooltip=[alt.Tooltip('date:T', format='%B %Y'), alt.Tooltip('Actual:Q', format=',.0f')],
    )
    projection = series.mark_line(color='#086B60', strokeDash=[5, 4]).encode(y='Forecast:Q')
    endpoint = series.transform_filter('isValid(datum.Forecast) && !isValid(datum.Actual)').encode(
        y='Forecast:Q', tooltip=[alt.Tooltip('date:T', format='%B %Y'), alt.Tooltip('Forecast:Q', format=',.0f')]
    )
    chart_layers = (recorded + projection + endpoint.mark_point(filled=True, size=90, color='#086B60')
                    + endpoint.mark_text(text='Forecast', align='right', dy=-15, color='#086B60'))
    st.altair_chart(chart_layers.properties(height=300), width='stretch',
                    alt=f'{country} recorded arrivals over 24 months, followed by a forecast of {estimate.forecast:,.0f} for {estimate.date:%B %Y}.')
    st.caption('Unexpected travel disruptions can change demand. The forecast has no validated prediction interval.')
    st.subheader('How the forecast was calculated')
    components = {config['cat_kind']: round(estimate.catboost)}
    if config['chosen_model'] == 'Hybrid CatBoost ensemble':
        weight = config['blend_weight']
        baseline = 'Growth-adjusted seasonal forecast' if config['blend_base'] == 'Seasonal growth' else config['blend_base']
        components[baseline] = round(estimate.baseline)
        st.caption(f"{weight:.0%} {config['cat_kind']} + {1 - weight:.0%} {baseline.lower()}.")
    components['Final forecast'] = round(estimate.forecast)
    st.table(pd.Series(components, name='Arrivals').rename_axis('Component').reset_index(),
             hide_index=True, alt='Arrival estimates from each component and the final forecast.')
    with st.expander('What influenced the CatBoost estimate?'):
        contributions = explain(model, row).set_index('feature')['SHAP contribution']
        st.bar_chart(contributions, alt='Feature contributions to the selected market’s CatBoost estimate.')
        st.caption('SHAP measures feature contributions to the CatBoost output on its fitted target scale. For this release the scale is log arrivals.')


def show_markets(predictions):
    st.caption(f'{predictions.date.iloc[0]:%B %Y} forecast · The 20 largest source markets by 2023 arrivals')
    ranking = predictions[['country', 'forecast', 'lag12']].sort_values('forecast', ascending=False).copy()
    ranking['YoY forecast %'] = (ranking.forecast / ranking.lag12.replace(0, float('nan')) - 1) * 100
    st.subheader('Predicted arrivals by market')
    st.bar_chart(ranking, x='country', y='forecast', horizontal=True, sort='-forecast',
                 x_label='Source market', y_label='Predicted arrivals', height=540,
                 alt='Source markets ranked by predicted arrivals, largest first.')
    st.subheader('Market comparison')
    st.caption('Year-over-year change compares the forecast with recorded arrivals in the same month last year.')
    st.dataframe(ranking.round(1), hide_index=True, column_config={
        'country': 'Source market',
        'forecast': st.column_config.NumberColumn('Predicted arrivals', format='localized'),
        'lag12': st.column_config.NumberColumn('Same month last year', format='localized'),
        'YoY forecast %': st.column_config.NumberColumn('Year-over-year change', format='%.1f%%'),
    }, alt='Forecast, prior-year arrivals, and percentage change for each ranked market.')
    st.download_button('Download market forecast CSV', ranking.to_csv(index=False), 'forecast.csv', 'text/csv', icon=':material/download:')


def show_evaluation(config):
    selected = config['chosen_model']
    metrics = results('metrics.csv').set_index('model')
    score = metrics.loc[selected]
    st.caption(f'Model selected during validation · {selected}')
    st.subheader('Validation · 2024–2025')
    metric_card(st, 'validation', 'Weighted absolute percentage error (WAPE)', f'{score.validation_WAPE:.2f}%')
    st.subheader('Retrospective · Jan–Nov 2026')
    retrospective, error, fit = st.columns(3)
    metric_card(retrospective, 'retrospective', 'WAPE', f'{score.WAPE:.2f}%')
    metric_card(error, 'error', 'Mean absolute error (arrivals)', f'{score.MAE:,.0f}')
    metric_card(fit, 'fit', 'R²', f'{score.R2:.3f}')
    st.caption('WAPE divides total absolute error by total actual arrivals. Lower values mean smaller errors. Large markets carry more weight.')
    comparison = metrics[['validation_WAPE', 'WAPE']].sort_values('validation_WAPE')
    comparison.columns = ['Validation WAPE (%)', 'Jan–Nov 2026 WAPE (%)']
    st.subheader('Model comparison')
    st.dataframe(comparison.round(2), alt='Validation and retrospective WAPE by model.')
    with st.expander('Why this model?'):
        st.write('CatBoost learns interactions between market, season and recent arrivals. The seasonal component adjusts last year’s count using recent year-over-year growth. We compared their blended forecasts with seasonal rules and Ridge on later months.')
        st.write('The 50/50 blend had the lowest pooled WAPE in the two annual validation folds. Seasonal growth alone had lower WAPE in 2026. Earlier exploration had already examined 2026, so these scores are retrospective.')
        st.dataframe(metrics[['MAE', 'RMSE', 'R2']].round(3), alt='Retrospective error and fit metrics by model.')
    test = results('test_predictions.csv')
    st.subheader('Performance by market')
    country = st.selectbox('Inspect a market', config['countries'], width=360)
    observed = test[test.country == country].set_index('date')
    country_scores = results('country_metrics.csv').set_index('country')
    st.metric(f'{country} WAPE (Jan–Nov 2026)', f"{country_scores.loc[country, 'WAPE']:.2f}%")
    st.line_chart(observed[['arrivals', selected, 'Seasonal growth']].rename(columns={'arrivals': 'Recorded arrivals'}),
                  x_label='Month', y_label='Arrivals', alt=f'Recorded arrivals and model estimates for {country}.')
    st.caption('Each one-month forecast uses actual arrivals through the preceding month, assuming they were available then.')
    with st.expander('Market errors, hyperparameters and feature importance'):
        st.dataframe(country_scores.round(3), alt='Error metrics for individual markets.')
        st.write('Selected CatBoost parameters')
        st.json(config['parameters'])
        st.dataframe(results('tuning.csv').round(3), hide_index=True, alt='Model tuning results.')
        st.bar_chart(results('feature_importance.csv').set_index('feature')['importance'], alt='Relative importance of CatBoost features.')


def main():
    st.set_page_config(page_title='LankaTour AI | Tourism demand', page_icon='🌴', layout='wide')
    history, config, model, predictions = load_app_data()
    st.html('''<style>
        [class*="st-key-card_"] { background: #fff; }
        .st-key-card_forecast { background: #eaf5ef; border-top: 3px solid #086b60; }
        .st-key-navigation label:has(input:checked) {
            background: #2b5750; border-radius: .5rem; font-weight: 650;
        }
        .st-key-navigation label:has(input) { padding: .45rem .65rem; }
    </style>''')
    st.sidebar.header('LankaTour AI', anchor=False)
    st.sidebar.caption('Sri Lanka tourism demand forecasting · CM3720')
    st.sidebar.divider()
    page = st.sidebar.radio('Explore', ['Tourism overview', 'Demand forecast', 'Market intelligence', 'Model evaluation'],
                            key='navigation')
    st.sidebar.divider()
    st.sidebar.caption(f'Historical data through {history.date.max():%B %Y}.')
    st.title(page, anchor=False)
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
