# WeatherAUS

[![Live Demo](docs/live-demo.svg)](https://weatheraus-ml.streamlit.app/)

Choose a station, date and model in your browser. The [cloud app](https://github.com/parlakachyaren-create/WeatherAUS/tree/streamlit-cloud) uses precomputed results for historical observations. No installation or sign-in required.

[По-русски](README.ru.md) · [Rain classification](notebooks/01_classification.ipynb) · [Weather clusters](notebooks/02_clustering.ipynb) · [Temperature regression](notebooks/03_regression.ipynb)

How often do rain warnings come true? How much does an afternoon observation improve an estimate of the day's high? This project explores **145,460 daily observations from 49 Australian weather stations** using pandas, scikit-learn and a Streamlit app.

![K-Means, DBSCAN and Ward clustering on the same 3,000 station-days, projected onto two principal components](docs/weather-clusters.png)

*Each dot represents one day at one station. All three methods use the same 12 standardized features. The two PCA axes show 59.2% of their variance. Gray points in the middle panel are DBSCAN noise.*

## What the experiments found

| Question | Experiment | Result |
| --- | --- | --- |
| Will it rain tomorrow? | Compare KNN, linear SVM and Random Forest against an always-dry baseline on 25,974 station-days. | Random Forest had the highest rain-class F1 **(0.588)** and ROC-AUC **(0.873)**. Only **48.0%** of rainy days were detected, even though **75.8%** of warnings were correct. |
| Which days have similar weather? | Compare K-Means, DBSCAN and Ward clustering on the same 3,000 observations. Keep the next-day rain label out of the features. | In the three-cluster K-Means analysis, rain followed **43.7%** of days in the most humid group and about **17%** in the other two. These are sample frequencies. |
| How accurately can we estimate the day's maximum temperature? | Compare linear regression, LASSO and Ridge on 26,241 station-days. | Adding the 3 pm measurements and peak wind gust reduced linear regression MAE from **2.42 °C to 1.64 °C**. The three models differed by less than 0.002 °C with all 11 features. |

**Evaluation.** The supervised models use earlier dates for training and 1 January 2016 through 25 June 2017 for testing. The rain experiment leaves a one-day gap at each split because its label refers to tomorrow. Temperature regularization is tuned with five expanding annual splits. Imputation and scaling are fitted within each training split. Randomized steps use seed 42.

**Limits.** The historical archive supports retrospective comparisons at known stations. The temperature model estimates a same-day high using observations that can arrive during the day. The seven-feature version also requires checking when daily minimum temperature and rainfall become available before using it at 9 am.

## Run the Streamlit app

Use Python 3.12. Download [Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package) and extract `weatherAUS.csv` into `data/`. See the [data notes](data/README.md) for the exact file used here.

```sh
git clone https://github.com/parlakachyaren-create/WeatherAUS.git
cd WeatherAUS
python -m venv .venv
```

On Windows, run these commands from the project directory after placing the CSV in `data/`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. On Windows, [start_weather.cmd](start_weather.cmd) launches the app after setup.

The interface and notebook explanations are in Russian. Select a station, an observation date and an algorithm. The first request trains the models for that section and caches the results locally. The app uses the historical CSV and runs on your computer.

**Try it.** Choose **Температура** (temperature), **Darwin**, **03.08.2016**, **Линейная** (linear regression) and **11** features. The app shows an estimated maximum of **32.0 °C** against **31.6 °C** measured. Switch to **7** features to see how withholding afternoon measurements and peak gust changes the estimate.

## Reproduce the analysis

Install [the notebook dependencies](requirements.txt) in the same environment with `python -m pip install -r requirements.txt` using its Python interpreter. Open [notebooks](notebooks/) in VS Code with the Jupyter extension, select the environment and run any notebook from top to bottom. Saved tables and plots are also viewable directly on GitHub.

- [app.py](app.py) renders the three experiments, model comparisons and the observation archive.
- [src/weather_data.py](src/weather_data.py) validates columns, dates, station-day uniqueness and rain labels.
- [src/weather_models.py](src/weather_models.py) reproduces the final model settings from the notebooks.
