"""Features use only information available through the previous calendar month."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
FEATURES=['country','month_sin','month_cos','lag1','lag2','lag3','lag6','lag12','roll3','roll6','std3','growth3','season_growth','market_share']

def build(data, countries, next_month=False):
    data=data.copy();data['date']=pd.to_datetime(data.date)
    last=data.date.max(); dates=pd.date_range(data.date.min(),last+pd.offsets.MonthBegin(int(next_month)),freq='MS')
    total=data.groupby('date').arrivals.sum().reindex(dates)
    panel=data.pivot(index='date',columns='country',values='arrivals').reindex(index=dates,columns=countries)
    rows=[]
    for country in countries:
        y=panel[country]; f=pd.DataFrame({'date':dates,'country':country,'arrivals':y.values})
        f['month_sin']=np.sin(2*np.pi*dates.month/12); f['month_cos']=np.cos(2*np.pi*dates.month/12)
        for lag in [1,2,3,6,12]:f[f'lag{lag}']=y.shift(lag).values
        for n in [3,6]:f[f'roll{n}']=y.shift(1).rolling(n).mean().values
        f['std3']=y.shift(1).rolling(3).std().values
        prev=y.shift(1).rolling(3).sum(); prev_year=y.shift(13).rolling(3).sum()
        f['growth3']=(np.log1p(prev)-np.log1p(prev_year)).values
        f['season_growth']=(f.lag12+1)*np.exp(f.growth3)-1
        f['market_share']=(y.shift(1)/total.shift(1).replace(0,np.nan)).values
        rows.append(f)
    return pd.concat(rows,ignore_index=True).sort_values(['date','country']).reset_index(drop=True)
