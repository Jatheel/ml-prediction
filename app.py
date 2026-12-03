"""Streamlit decision-support dashboard. Run: python -m streamlit run app.py"""
import pandas as pd
import streamlit as st
from src.features import ROOT
from src.predict import load, forecast, explain

st.set_page_config(page_title='LankaTour AI | Tourism demand',page_icon='🌴',layout='wide')
@st.cache_resource
def resources():return load()
@st.cache_data
def results(name):return pd.read_csv(ROOT/'results'/name)

d,config,model,ridge=resources(); f=forecast(d,config,model,ridge)
metrics=results('metrics.csv'); selected=config['chosen_model']; score=metrics.loc[metrics.model==selected].iloc[0]
st.title('LankaTour AI')
st.caption('Sri Lanka tourism demand forecasting • CM3720 • Historical monthly arrivals from SLTDA')
st.sidebar.header('Navigation')
page=st.sidebar.radio('Explore',['Tourism overview','Demand forecast','Market intelligence','Model evaluation'])
st.sidebar.caption(f'Data through {d.date.max():%B %Y}. Forecasts are estimates, not official projections.')
if page=='Tourism overview':
    st.subheader('A changing tourism industry')
    a=d.groupby('date').arrivals.sum(); annual=a.groupby(a.index.year).sum()
    c1,c2,c3=st.columns(3);c1.metric('2025 arrivals',f'{annual.loc[2025]:,}');c2.metric('2026 Jan–Nov',f'{annual.loc[2026]:,}');c3.metric('Months of history',str(d.date.nunique()))
    st.line_chart(a.rename('Arrivals'));st.caption('Monthly national totals reconstructed from source-market rows. 2026 is incomplete.')
    st.subheader('Seasonal differences between source markets')
    choices=st.multiselect('Markets',config['countries'],default=['India','Russian Federation','United Kingdom'])
    st.line_chart(d[d.country.isin(choices)&(d.date>='2023-01-01')].pivot(index='date',columns='country',values='arrivals'))
    st.info('2019–2022 includes substantial disruptions. The fitted models focus on 2023 onward; earlier data provides historical context and lag features.')
elif page=='Demand forecast':
    st.subheader('One-month-ahead demand forecast')
    country=st.selectbox('Choose a source market',config['countries']); row=f[f.country==country]; x=row.iloc[0]
    st.caption(f'Forecast month: {x.date:%B %Y}. Choose a country to run the saved model.')
    a,b,c=st.columns(3);a.metric('Predicted arrivals',f'{x.forecast:,.0f}',f'{(x.forecast/x.lag12-1)*100:+.1f}% vs same month last year' if x.lag12 else None);b.metric('Previous month',f'{x.lag1:,.0f}');c.metric('Same month last year',f'{x.lag12:,.0f}')
    hist=d[d.country==country].set_index('date').arrivals.tail(24).rename('Actual').to_frame();hist.loc[x.date,'Forecast']=x.forecast
    st.line_chart(hist)
    st.write('Forecast components');st.dataframe(pd.DataFrame({'Component':['CatBoost','Growth-adjusted seasonal or Ridge baseline','Final forecast'],'Arrivals':[round(x.catboost),round(x.baseline),round(x.forecast)]}),hide_index=True)
    st.subheader('Why the CatBoost component produced this estimate')
    st.bar_chart(explain(model,row).set_index('feature')['SHAP contribution']);st.caption('SHAP contributions explain the CatBoost component on its fitted target scale (log-count, residual or count). They do not directly explain the entire ensemble or causal effects.')
    st.warning('Unexpected travel disruptions cannot be forecast reliably from past arrivals alone. No prediction interval has been validated.')
elif page=='Market intelligence':
    st.subheader('Source market opportunities')
    ranking=f[['country','forecast','lag12']].copy();ranking['YoY forecast %']=(ranking.forecast/ranking.lag12-1)*100;ranking=ranking.sort_values('forecast',ascending=False)
    st.bar_chart(ranking.set_index('country').forecast);st.dataframe(ranking.round(1),hide_index=True)
    st.caption('Only the 20 source markets selected from 2023 arrivals are modeled. Their sum is not a national forecast.')
    st.download_button('Download market forecast CSV',ranking.to_csv(index=False),'forecast.csv','text/csv')
else:
    st.subheader('Evaluation on January–November 2026')
    a,b,c=st.columns(3);a.metric('R²',f'{score.R2:.3f}');b.metric('WAPE',f'{score.WAPE:.2f}%');c.metric('MAE',f'{score.MAE:,.0f}')
    st.write('Validation-selected model:',selected);st.dataframe(metrics.round(3),hide_index=True);st.bar_chart(metrics.set_index('model')['WAPE'])
    st.caption('Lower WAPE is better. Strong baselines sometimes outperform the ensemble in 2026; the selected model was chosen using 2024–2025 validation, not the 2026 scores.')
    test=results('test_predictions.csv');country=st.selectbox('Inspect a market',config['countries']);g=test[test.country==country].set_index('date');st.line_chart(g[['arrivals',selected,'Seasonal growth']]);st.dataframe(results('country_metrics.csv').round(3),hide_index=True)
    st.subheader('Hyperparameter search');st.dataframe(results('tuning.csv').round(3),hide_index=True);st.json(config['parameters'])
    st.subheader('Global CatBoost component feature importance');st.bar_chart(results('feature_importance.csv').set_index('feature')['importance'])
    st.caption('Rolling one-step evaluation assumes the previous actual month has been reported. Earlier exploratory experiments had already inspected 2026, so this is not a completely untouched confirmatory test.')
st.divider();st.caption('Data source: Sri Lanka Tourism Development Authority | https://www.sltda.gov.lk/en/tourist-arrivals-from-all-countries | Educational prototype')
