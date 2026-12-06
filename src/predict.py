"""Load the production model and make a one-month-ahead forecast."""
import json
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from src.features import ROOT, build, FEATURES
from src.train import infer_cat

def load():
    data=pd.read_csv(ROOT/'data/processed/tourism_monthly.csv',parse_dates=['date'])
    config=json.loads((ROOT/'models/config.json').read_text())
    model=CatBoostRegressor();model.load_model(str(ROOT/'models/forecast.cbm'))
    uses_ridge = config['chosen_model'] == 'Hybrid CatBoost ensemble' and config['blend_base'] == 'Ridge'
    ridge = joblib.load(ROOT/'models/ridge.joblib') if uses_ridge else None
    return data,config,model,ridge

def forecast(data,config,model,ridge=None):
    f=build(data,config['countries'],next_month=True)
    f=f[f.date>data.date.max()].dropna(subset=FEATURES).copy()
    if len(f)!=len(config['countries']):raise ValueError('Incomplete recent history for one or more trained markets.')
    f['catboost']=infer_cat(config['cat_kind'],model,f)
    f['forecast'] = f.catboost
    if config['chosen_model'] == 'Hybrid CatBoost ensemble':
        f['baseline'] = (np.maximum(0, ridge.predict(f[FEATURES]))
                         if config['blend_base'] == 'Ridge' else f.season_growth.clip(lower=0))
        w = config['blend_weight']
        f['forecast'] = w * f.catboost + (1 - w) * f.baseline
    return f

def explain(model, row):
    values=model.get_feature_importance(Pool(row[FEATURES],cat_features=['country']),type='ShapValues')[0]
    return pd.DataFrame({'feature':FEATURES,'SHAP contribution':values[:-1]}).sort_values('SHAP contribution',key=abs,ascending=False)

if __name__=='__main__':
    d,c,m,r=load(); f=forecast(d,c,m,r); print(f[['date','country','forecast']].to_string(index=False))
