# Dataset card — Sri Lankan monthly tourist arrivals

## Source and scope
Sri Lanka Tourism Development Authority (SLTDA), [Tourist Arrivals from All Countries](https://www.sltda.gov.lk/en/tourist-arrivals-from-all-countries). Nine user-supplied annual workbooks, January 2018 to November 2026. The first worksheet of each workbook was used. `src/prepare_data.py` lists their original filenames. No December 2026 observation exists in the inputs.

## Size and schema
20,458 unique market-month observations, 205 normalized source-market labels, 107 calendar months. Labels include countries, territories and other source categories; this is not a count of sovereign nations. Not every label appears every year.

| Column | Type | Description |
|---|---|---|
| date | ISO date | First day of observation month |
| country | string | Normalized source-market label |
| arrivals | integer | Non-negative monthly arrival count |

## Processing and checks
Numbered rows only; repeated headers and aggregate rows excluded. Country labels standardized through documented rules; three 2020 split labels joined. Twenty-two remaining blank cells were treated as zero only because their row totals reconcile. Country aliases sharing the same calendar month were aggregated by summing arrivals. All 107 country-summed monthly totals exactly match reported monthly totals. `validation_summary.csv` records the yearly reconciliation; `source_audit.csv` records original labels, row numbers and blank indicators. National totals are unaffected by normalization. Ambiguous Congo label remains unspecified. Some minor labels may require further manual review.

## Modeling scope
The top 20 markets by total arrivals in 2023 are selected using information available before validation and evaluation; the dataset retains all source markets. 2023–2026 model rows are filtered to complete lag features. Earlier data is used for historical analysis and lag creation.

## Limitations and access
Data records arrivals rather than individual travelers, spending or occupancy; country-market definitions may vary. Missing source-market rows are not automatically converted to zeros. Pandemic and crisis-related distribution shift affects forecasting. No external causal variables included. Report publication/revision delays are not modeled; one-step forecasts assume preceding actual counts have been released. The dataset is not an official forecast. SLTDA terms apply; confirm permission for public redistribution of the processed CSV before publishing; no independent open-data license has been confirmed. [Processed CSV at the assessed revision](https://github.com/Jatheel/ml-prediction/blob/23819b23f5c03df9874ab9028fb0d7105d645a98/data/processed/tourism_monthly.csv).
