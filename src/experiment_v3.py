"""Controlled CatBoost experiments; no 2026 data or production model changes."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from src.features import ROOT, FEATURES, build

FOLDS = pd.to_datetime(['2024-01-01','2024-07-01','2025-01-01','2025-07-01'])
PARAMS = dict(depth=5, iterations=200, learning_rate=.06, l2_leaf_reg=3,
              random_seed=42, thread_count=3, verbose=False,
              allow_writing_files=False, cat_features=['country'])
GROUPS = {'A Calendar': FEATURES[:3], 'B + Lags': FEATURES[:8],
          'C + Rolling': FEATURES[:11], 'D + Growth': FEATURES[:13],
          'E + Market share': FEATURES[:]}

def load_history():
    d = pd.read_csv(ROOT/'data/processed/tourism_monthly.csv',parse_dates=['date'])
    return d[d.date<'2026-01-01'].copy()

def check_no_future_leakage(d,countries):
    cutoff = pd.Timestamp('2024-07-01')
    full = build(d,countries).set_index(['date','country']).sort_index()
    changed = d.copy()
    changed.loc[changed.date>=cutoff,'arrivals'] += 100000
    altered = build(changed,countries).set_index(['date','country']).sort_index()
    before = full.index.get_level_values('date')<=cutoff
    pd.testing.assert_frame_equal(full.loc[before,FEATURES[1:]],altered.loc[before,FEATURES[1:]])
    hist = build(d[d.date<cutoff],countries,next_month=True).set_index(['date','country']).sort_index()
    pd.testing.assert_frame_equal(full.loc[pd.IndexSlice[cutoff,:],FEATURES[1:]],hist.loc[pd.IndexSlice[cutoff,:],FEATURES[1:]])
    print('Leakage checks passed: future mutation and truncated-history equivalence.')

def summarize(out):
    p=out.copy(); p['ae']=(p.arrivals-p.prediction).abs(); p['se']=(p.arrivals-p.prediction)**2; p['signed']=p.prediction-p.arrivals
    keys=['experiment','candidate']
    s=p.groupby(keys).agg(n=('arrivals','size'),actual=('arrivals','sum'),ae=('ae','sum'),se=('se','sum'),bias=('signed','sum'))
    assert (s.n==480).all()
    s['pooled_WAPE']=100*s.ae/s.actual; s['MAE']=s.ae/s.n; s['RMSE']=np.sqrt(s.se/s.n); s['bias_pct']=100*s.bias/s.actual
    country=p.groupby(keys+['country'])[['ae','arrivals']].sum()
    s['macro_country_WAPE']=(100*country.ae/country.arrivals.replace(0,np.nan)).groupby(level=keys).mean()
    fold=p.groupby(keys+['fold'])[['ae','arrivals']].sum()
    return s[['n','pooled_WAPE','macro_country_WAPE','MAE','RMSE','bias_pct']].join((100*fold.ae/fold.arrivals).unstack()).reset_index().sort_values(['experiment','pooled_WAPE'])

def run():
    d=load_history(); ranking=d[d.date.dt.year==2023].groupby('country').arrivals.sum().sort_values(ascending=False)
    top50=ranking.head(50).index.tolist(); top20=top50[:20]
    check_no_future_leakage(d,top20)
    panel=build(d,top50).dropna(subset=FEATURES+['arrivals']).copy()
    assert np.isfinite(panel[FEATURES[1:]].to_numpy()).all()
    specs=[('Feature ablation',label,cols,'2023-01-01',20) for label,cols in GROUPS.items()]
    specs += [('Training window',start,FEATURES,start,20) for start in ['2020-01-01','2022-01-01','2023-01-01']]
    specs += [('Training scope',f'Top {size}',FEATURES,'2023-01-01',size) for size in [20,30,50]]
    records,counts,cache=[],[],{}
    for experiment,candidate,cols,begin,size in specs:
        for fold in FOLDS:
            train=panel[(panel.date>=begin)&(panel.date<fold)&panel.country.isin(top50[:size])]
            valid=panel[(panel.date>=fold)&(panel.date<fold+pd.DateOffset(months=6))&panel.country.isin(top20)]
            assert len(valid)==120 and train.date.max()<valid.date.min()
            key=(tuple(cols),begin,size,fold)
            if key not in cache:
                model=CatBoostRegressor(**PARAMS)
                model.fit(train[cols],np.log1p(train.arrivals))
                cache[key]=np.maximum(0,np.expm1(model.predict(valid[cols])))
            rows=valid[['date','country','arrivals']].copy()
            rows['experiment'],rows['candidate'],rows['fold']=experiment,candidate,str(fold.date())
            rows['prediction']=cache[key]; records.append(rows)
            counts.append(dict(experiment=experiment,candidate=candidate,fold=str(fold.date()),train_rows=len(train),validation_rows=len(valid),train_markets=train.country.nunique()))
        print(f'Completed: {experiment} / {candidate}',flush=True)
    out=pd.concat(records,ignore_index=True); summary=summarize(out)
    path=ROOT/'results/phase2'; path.mkdir(parents=True,exist_ok=True)
    summary.to_csv(path/'controlled_experiments.csv',index=False)
    out.to_csv(path/'controlled_predictions.csv',index=False)
    pd.DataFrame(counts).to_csv(path/'controlled_fold_counts.csv',index=False)
    print(summary.round(2).to_string(index=False)); print('Validation only; production artifacts unchanged.')
    return summary

if __name__=='__main__': run()
