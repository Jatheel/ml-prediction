"""Validation-only comparison of scale-normalized forecasts; leaves V1 untouched."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from src.features import ROOT, build, FEATURES
from src.train import fit_ridge

def main():
    d=pd.read_csv(ROOT/'data/processed/tourism_monthly.csv',parse_dates=['date'])
    d=d[d.date<'2026-01-01']
    countries=d[d.date.dt.year==2023].groupby('country').arrivals.sum().nlargest(20).index.tolist()
    f=build(d,countries)
    f['scale']=f.roll6.clip(lower=1)
    f['log_scale']=np.log1p(f.scale)
    f['momentum']=np.log1p(f.lag1)-np.log1p(f.lag3)
    count_features=['lag1','lag2','lag3','lag6','lag12','roll3','std3','season_growth']
    for c in count_features:f[c+'_relative']=f[c]/f.scale
    rel=['country','month_sin','month_cos','log_scale','growth3','market_share','momentum']+[c+'_relative' for c in count_features]
    f=f[f.date>='2023-01-01'].dropna(subset=rel+FEATURES+['arrivals'])
    records=[]
    for start in pd.to_datetime(['2024-01-01','2024-07-01','2025-01-01','2025-07-01']):
        t=f[f.date<start];v=f[(f.date>=start)&(f.date<start+pd.DateOffset(months=6))].copy()
        base=v.season_growth.clip(lower=0)
        def cat(cols,y,depth=3,iterations=150,learning_rate=.05,l2=5):
            m=CatBoostRegressor(iterations=iterations,depth=depth,learning_rate=learning_rate,l2_leaf_reg=l2,random_seed=42,thread_count=3,verbose=False,allow_writing_files=False,cat_features=['country'])
            m.fit(t[cols],y);return m.predict(v[cols])
        direct=np.maximum(0,np.expm1(cat(FEATURES,np.log1p(t.arrivals),5,200,.06,3)))
        relative=np.maximum(0,cat(rel,t.arrivals/t.scale)*v.scale)
        residual=np.maximum(0,cat(rel,(t.arrivals-t.season_growth.clip(lower=0))/t.scale)*v.scale+base)
        ridge=np.maximum(0,fit_ridge(t).predict(v[FEATURES]))
        preds={'Seasonal naive':v.lag12,'Seasonal growth':base,'Ridge':ridge,'Reference hybrid (new folds)':.5*base+.5*direct,'Relative CatBoost':relative,'Relative residual CatBoost':residual,'Relative hybrid':.5*base+.5*relative,'Relative residual hybrid':.5*base+.5*residual,'Relative CatBoost + Ridge':.5*ridge+.5*relative,'Direct CatBoost':direct,'Direct CatBoost + Ridge':.5*ridge+.5*direct,'Three-way ensemble':.4*ridge+.3*base+.3*direct,'Seasonal hybrid 25% CatBoost':.75*base+.25*direct,'Seasonal hybrid 75% CatBoost':.25*base+.75*direct}
        for name,p in preds.items():
            rows=v[['date','country','arrivals']].copy();rows['fold']=str(start.date());rows['model']=name;rows['prediction']=np.asarray(p);records.append(rows)
    out=pd.concat(records,ignore_index=True);out['error']=(out.arrivals-out.prediction).abs()
    def wape(g):return 100*g.error.sum()/g.arrivals.sum()
    fold=out.groupby(['model','fold'])[['error','arrivals']].sum();fold['WAPE']=100*fold.error/fold.arrivals
    all_=out.groupby('model')[['error','arrivals']].sum();all_['pooled_WAPE']=100*all_.error/all_.arrivals
    per=out.groupby(['model','country'])[['error','arrivals']].sum();per['WAPE']=100*per.error/per.arrivals
    summary=fold.WAPE.unstack().join(all_.pooled_WAPE).join(per.WAPE.groupby('model').mean().rename('macro_country_WAPE')).sort_values('pooled_WAPE')
    (ROOT/'results').mkdir(exist_ok=True);summary.to_csv(ROOT/'results/experiment_v2_validation.csv');out.to_csv(ROOT/'results/experiment_v2_predictions.csv',index=False)
    print(summary.round(2).to_string());print('Validation only. No 2026 observations used in this experiment.')

if __name__=='__main__':main()
