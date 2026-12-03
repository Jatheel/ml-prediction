"""Convert the nine supplied SLTDA workbooks to monthly observations; reconcile totals."""
from pathlib import Path
import re
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    2018: '1f57ba68a4949cbc2d4588b17429dfb7.xlsx',
    2019: '914838f70eff587cef760526192b272b.xlsx',
    2020: 'Tourist Arrivals - 20203945423401.xlsx',
    2021: 'Tourist Arrival - January to December 2021549178717.xlsx',
    2022: 'Tourist Arrivals All Countries - 2022(Jan - Dec)862066154.xlsx',
    2023: 'All Countries 2023 ( Jan _ Dec).xlsx',
    2024: 'All-Countries-2024-Jan-Dec.xlsx',
    2025: 'All_Countries_Jan_ Dec_ 2025 Final.xlsx',
    2026: 'All_Countries-Jan-Nov-2026..xlsx',
}
ALIASES = {
    'bosnia':'Bosnia And Herzegovina', 'brunei darussalam':'Brunei',
    'burkina':'Burkina Faso', 'cote d\'lvoire':"Cote d'Ivoire", 'cote divoire':"Cote d'Ivoire",
    'democratic republic of congo':'Democratic Republic of Congo',
    'republic of congo':'Republic of Congo', 'gambia, the':'Gambia', 'the gambia':'Gambia',
    'kosovar':'Kosovo', 'republic of zimbabwe':'Zimbabwe', 'seychells':'Seychelles',
    'saint vincent and the grenadi':'Saint Vincent and the Grenadines',
    'south africa- zuid afrika':'South Africa', 'south africa-zuid afrika':'South Africa',
    'united states of america':'United States', 'usa':'United States',
    'viet nam':'Vietnam', 'france (french republic)':'France',
    'slovak republic':'Slovakia', 'slovakia(slovak republic)':'Slovakia',
    'serbia.':'Serbia', 'soloman islands':'Solomon Islands',
    'saint vincent the grenadi':'Saint Vincent and the Grenadines',
    'saint vincent and the grenadines':'Saint Vincent and the Grenadines',
    'saint vincent and grenadines':'Saint Vincent and the Grenadines',
    'congo, democratic republic of the':'Democratic Republic of Congo',
    'congo the dem repof the':'Democratic Republic of Congo',
    'congo, the democratic republic':'Democratic Republic of Congo',
    'congo, republic of the':'Republic of Congo', 'congo, republic of.':'Republic of Congo',
    'congo':'Congo (unspecified)', 'taiwan (republic of china)':'Taiwan',
    'taiwan province of china':'Taiwan', 'swaziland':'Eswatini',
    'macedonia':'North Macedonia', 'netherland antilles':'Netherlands Antilles',
    'guinea- bissau':'Guinea-Bissau', 'syrian arab republic':'Syria',
    'lao':'Laos', 'cote d\'ivoire':'Cote d\'Ivoire', 'russian federation':'Russian Federation',
}
def canonical(raw, year):
    name = ' '.join(str(raw).split()).lower().replace('&','and')
    if name in ALIASES: return ALIASES[name]
    if year == 2018: name = name.split(',')[0].strip()
    if name.startswith('lao ' ) or name.startswith('lao,'): name='laos'
    if name.startswith('libya('): name='libya'
    if name.startswith('yemen ('): name='yemen'
    if name.startswith('zambia(') or name.startswith('zambia ('): name='zambia'
    return ALIASES.get(name, name.title())

def prepare():
    records, audits = [], []
    for year, filename in FILES.items():
        ws = load_workbook(ROOT/'data/raw'/filename, read_only=True, data_only=True).worksheets[0]
        rows = list(ws.iter_rows(max_col=18, values_only=True))
        h,c = next((i,j) for i,r in enumerate(rows[:10]) for j,v in enumerate(r) if str(v).strip().lower()=='country')
        n=11 if year==2026 else 12
        country_rows=[]
        for i,r in enumerate(rows[h+1:],h+2):
            if not isinstance(r[c-1],(int,float)): continue
            assert r[c] is not None, (year,i)
            country_rows.append((i,str(r[c]).strip(),list(r[c+1:c+1+n]),r[c+1+n]))
        # Three 2020 names and their observations were split into two consecutive rows.
        if year==2020:
            merged=[]; k=0
            while k<len(country_rows):
                i,name,values,total=country_rows[k]
                if name in ['CENTRAL AFRICAN','DOMINICAN','EQUATORIAL']:
                    j,other,more,total=country_rows[k+1]
                    assert other in ['REPUBLIC','GUINEA'] and j==i+1
                    assert all(a is None or b is None for a,b in zip(values,more))
                    merged.append((i,name+' '+other,[a if a is not None else b for a,b in zip(values,more)],total)); k+=2
                else: merged.append(country_rows[k]); k+=1
            country_rows=merged
        reported=next(r for r in rows if str(r[c]).strip().lower()=='total' or str(r[c-1]).strip().lower()=='total')
        blank_count=0; year_records=[]
        for i,raw,values,total in country_rows:
            assert isinstance(total,(int,float)),(year,i,raw,total)
            assert all(v is None or (isinstance(v,(int,float)) and v>=0 and v==int(v)) for v in values)
            assert sum(v or 0 for v in values)==total,(year,i,raw,values,total)
            blank_count+=sum(v is None for v in values)
            for month,v in enumerate(values,1):
                year_records.append(dict(date=f'{year}-{month:02d}-01',country=canonical(raw,year),arrivals=int(v or 0),source_label=raw,source_year=year,source_row=i,blank_as_zero=int(v is None)))
        df=pd.DataFrame(year_records)
        summed=df.groupby('date').arrivals.sum().tolist()
        assert summed==list(reported[c+1:c+1+n]),(year,summed,reported)
        audits.append(dict(year=year,source_rows=len(country_rows),blank_cells_resolved=blank_count,months=n,monthly_totals_matched=n,arrivals=sum(summed)))
        records.extend(year_records)
    raw=pd.DataFrame(records)
    data=raw.groupby(['date','country'],as_index=False).arrivals.sum().sort_values(['date','country'])
    out=ROOT/'data/processed'; out.mkdir(parents=True,exist_ok=True)
    raw.to_csv(out/'source_audit.csv',index=False)
    data.to_csv(out/'tourism_monthly.csv',index=False)
    pd.DataFrame(audits).to_csv(out/'validation_summary.csv',index=False)
    print(pd.DataFrame(audits).to_string(index=False)); print(f'{len(data):,} unique country-month rows, {data.country.nunique()} distinct normalized labels, {data.date.nunique()} months')
    print('Top markets, 2023:',data[data.date.str.startswith('2023')].groupby('country').arrivals.sum().nlargest(20).to_string())
    return data
if __name__=='__main__': prepare()
