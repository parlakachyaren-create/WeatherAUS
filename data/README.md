# WeatherAUS data

Download [Rain in Australia on Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package). Extract the CSV to `data/weatherAUS.csv` relative to the repository root. The repository excludes the raw file. The loader expects UTF-8, comma-separated columns and dates in YYYY-MM-DD format.

| Property | File used in the experiments |
| --- | --- |
| Rows | 145,460 |
| Columns | 23 |
| Weather stations | 49 |
| Observation dates | 2007-11-01 to 2017-06-25 |
| Missing RainTomorrow labels | 3,267 |
| Missing MaxTemp values | 1,261 |

SHA-256 of the CSV used for the saved results

```text
573fd715cd69fcacc4df32024d823b450ae3edaae7e8ff2eeb623adbed424014
```

The [loader](../src/weather_data.py) verifies the schema and rejects duplicate station-day pairs. The experiments handle missing observations separately. The [notebooks](../notebooks/) include the preprocessing and evaluation steps.
