"""Tune on 2024/2025 only; evaluate fixed model on 2026 observed-history forecasts."""
import json
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.features import build, FEATURES, ROOT

def metrics(y,p):
    return {'MAE':float(mean_absolute_error(y,p)), 'RMSE':float(np.sqrt(mean_squared_error(y,p))), 'WAPE':float(np.abs(y-p).sum()/y.sum()*100), 'R2':float(r2_score(y,p))}

def cat(params):return CatBoostRegressor(**params,verbose=False,random_seed=42,thread_count=4,allow_writing_files=False,cat_features=['country'])
def fit_ridge(train):
    prep=ColumnTransformer([('country',OneHotEncoder(handle_unknown='ignore'),['country']),('num',StandardScaler(),[c for c in FEATURES if c!='country'])]); m=make_pipeline(prep,Ridge(alpha=10)); m.fit(train[FEATURES],train.arrivals); return m

def fit_cat(kind,params,train):
    target=train.arrivals if kind=='Count CatBoost' else np.log1p(train.arrivals)-anchor_log(kind,train)
    m=cat(params);m.fit(train[FEATURES],target);return m

def infer_cat(kind,m,test):
    p=m.predict(test[FEATURES]);return np.maximum(0,p if kind=='Count CatBoost' else np.expm1(p+anchor_log(kind,test)))

def fit_predict(kind, params, train, test):
    if kind=='Ridge':return np.maximum(0,fit_ridge(train).predict(test[FEATURES]))
    return infer_cat(kind,fit_cat(kind,params,train),test)

def anchor_log(kind, f):
    if kind=='Residual CatBoost':return np.log1p(f.lag12)
    if kind=='Growth Residual CatBoost':return np.log1p(f.season_growth.clip(lower=0))
    return 0

def predict_kind(kind,best,train,test):
    if kind in ['Previous month','Seasonal naive','Seasonal growth']:return np.maximum(0,test[{'Previous month':'lag1','Seasonal naive':'lag12','Seasonal growth':'season_growth'}[kind]].values)
    return fit_predict(kind,best.get(kind,{}),train,test)

def main():
    d=pd.read_csv(ROOT/'data/processed/tourism_monthly.csv',parse_dates=['date']); countries=d[d.date.dt.year==2023].groupby('country').arrivals.sum().nlargest(20).index.tolist()
    f=build(d,countries); f=f[f.date>='2023-01-01'].dropna(subset=FEATURES+['arrivals'])
    folds=[(f[f.date<pd.Timestamp(f'{y}-01-01')], f[f.date.dt.year==y]) for y in (2024,2025)]
    candidates=[dict(depth=depth,iterations=n,learning_rate=lr,l2_leaf_reg=l2) for depth,n,lr,l2 in [(4,250,.05,5),(5,350,.04,5),(6,400,.03,8),(4,150,.05,10),(3,250,.04,10),(5,200,.06,3)]]
    tuning=[];best={}
    for kind in ['Direct CatBoost','Residual CatBoost','Growth Residual CatBoost','Count CatBoost']:
        for p in candidates:
            y=np.concatenate([v.arrivals.values for _,v in folds]); pred=np.concatenate([fit_predict(kind,p,t,v) for t,v in folds]); score=metrics(y,pred)['WAPE'];tuning.append({'model':kind,**p,'validation_WAPE':score})
        winner=min((x for x in tuning if x['model']==kind),key=lambda x:x['validation_WAPE']);best[kind]={k:winner[k] for k in candidates[0]}
    validation={}; validation_predictions={}
    for kind in ['Previous month','Seasonal naive','Seasonal growth','Ridge','Direct CatBoost','Residual CatBoost','Growth Residual CatBoost','Count CatBoost']:
        y=np.concatenate([v.arrivals.values for _,v in folds]);pred=np.concatenate([predict_kind(kind,best,t,v) for t,v in folds]); validation[kind]=metrics(y,pred);validation_predictions[kind]=pred
    # Fit blend weights from out-of-time validation predictions; at least 25% CatBoost.
    candidates_blend=[]
    for base in ['Ridge','Seasonal growth']:
        for kind in best:
            for weight in [.25,.5,.75]:
                pred=weight*validation_predictions[kind]+(1-weight)*validation_predictions[base]
                candidates_blend.append((metrics(y,pred)['WAPE'],base,kind,weight))
    _,base,component,weight=min(candidates_blend)
    blend='Hybrid CatBoost ensemble';validation[blend]=metrics(y,weight*validation_predictions[component]+(1-weight)*validation_predictions[base]);
    chosen=min([*best,blend],key=lambda k:validation[k]['WAPE']); train=f[f.date<'2026-01-01'];test=f[f.date>='2026-01-01'].copy(); report=[]
    for kind in validation:
        p=(weight*test[component].values+(1-weight)*test[base].values) if kind==blend else predict_kind(kind,best,train,test);test[kind]=p;report.append({'model':kind,**metrics(test.arrivals.values,p),'validation_WAPE':validation[kind]['WAPE']})
    pd.DataFrame(report).to_csv(ROOT/'results/metrics.csv',index=False);pd.DataFrame(tuning).to_csv(ROOT/'results/tuning.csv',index=False)
    test[['date','country','arrivals']+list(validation)].to_csv(ROOT/'results/test_predictions.csv',index=False)
    country_metrics=[]
    for c,g in test.groupby('country'):country_metrics.append({'country':c,**metrics(g.arrivals.values,g[chosen].values)})
    pd.DataFrame(country_metrics).to_csv(ROOT/'results/country_metrics.csv',index=False)
    cat_kind = component if chosen == blend else chosen
    prod = fit_cat(cat_kind, best[cat_kind], f)
    prod.save_model(str(ROOT / 'models/forecast.cbm'))
    ridge_path = ROOT / 'models/ridge.joblib'
    if chosen == blend and base == 'Ridge':
        ridge = fit_ridge(f)
        joblib.dump(ridge, ridge_path)
    else:
        ridge_path.unlink(missing_ok=True)
    pd.DataFrame({'feature':FEATURES,'importance':prod.feature_importances_}).sort_values('importance',ascending=False).to_csv(ROOT/'results/feature_importance.csv',index=False)
    upcoming=build(d,countries,next_month=True);upcoming=upcoming[upcoming.date>d.date.max()].dropna(subset=FEATURES);assert len(upcoming)==20
    pred=infer_cat(cat_kind,prod,upcoming);
    if chosen==blend:pred=weight*pred+(1-weight)*(np.maximum(0,ridge.predict(upcoming[FEATURES])) if base=='Ridge' else upcoming.season_growth.clip(lower=0));
    upcoming['forecast']=pred;upcoming[['date','country','forecast','lag1','lag12']].to_csv(ROOT/'results/next_forecast.csv',index=False)
    config={'chosen_model':chosen,'parameters':best[cat_kind],'cat_kind':cat_kind,'blend_base':base,'blend_weight':weight,'countries':countries,'features':FEATURES,'train_rows':len(train),'test_rows':len(test),'production_rows':len(f),'validation_years':[2024,2025],'test_year':2026,'forecast_date':str(upcoming.date.iloc[0].date()),'validation':validation}
    (ROOT/'models/config.json').write_text(json.dumps(config,indent=2));print(pd.DataFrame(report).round(3).to_string(index=False));print('Selected:',chosen,best[cat_kind], 'rows',len(train),len(test));print(upcoming[['country','forecast']].to_string(index=False))
if __name__=='__main__':main()
