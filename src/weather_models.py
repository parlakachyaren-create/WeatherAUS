"""Воспроизведение итоговых экспериментов трёх ноутбуков WeatherAUS."""

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    adjusted_rand_score, f1_score, mean_absolute_error, precision_score,
    r2_score, recall_score, roc_auc_score, root_mean_squared_error, silhouette_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

SEED = 42
TEST_START = pd.Timestamp("2016-01-01")
RAIN_MODELS = ["Random Forest", "KNN", "LinearSVC"]
TEMP_MODELS = ["Линейная", "LASSO", "Ridge"]
CLUSTER_MODELS = ["K-Means", "DBSCAN", "Уорд"]
SHORT = ["MinTemp", "Rainfall", "WindSpeed9am", "Humidity9am", "Pressure9am", "Temp9am", "Month"]
FULL = SHORT + ["WindGustSpeed", "WindSpeed3pm", "Humidity3pm", "Pressure3pm"]
CLUSTER_FEATURES = [
    "MinTemp", "MaxTemp", "Rainfall", "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm",
    "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm", "Temp9am", "Temp3pm",
]


def rain_experiment(df):
    """Метки и оценки моделей на всех тестовых датах с известным ответом."""
    data = df.dropna(subset=["RainTomorrow"]).sort_values(["Date", "Location"])
    train = data[data.Date + pd.Timedelta(days=1) < TEST_START]
    test = data[data.Date >= TEST_START].copy()
    features = data.columns.drop(["Date", "RainTomorrow"])
    numeric = data[features].select_dtypes("number").columns.tolist()
    categorical = [c for c in features if c not in numeric]
    y = train.RainTomorrow.eq("Yes").astype(int)
    actual = test.RainTomorrow.eq("Yes").astype(int)
    metrics = []
    # Глубина 30 выбрана по F1 за 2015 год в 01_classification.
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=30, random_state=SEED, n_jobs=3
        ),
        "KNN": KNeighborsClassifier(n_neighbors=9, algorithm="brute"),
        "LinearSVC": LinearSVC(C=0.1, random_state=SEED, max_iter=5000),
    }
    for name, model in models.items():
        numbers = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler() if name != "Random Forest" else "passthrough",
        )
        text = make_pipeline(
            SimpleImputer(strategy="constant", fill_value="Unknown"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
        )
        prepare = ColumnTransformer([("num", numbers, numeric), ("cat", text, categorical)])
        pipeline = make_pipeline(prepare, model)
        pipeline.fit(train[features], y)
        if name == "LinearSVC":
            score = pipeline.decision_function(test[features])
            pred = score > 0
        else:
            score = pipeline.predict_proba(test[features])[:, 1]
            pred = score > 0.5
        test[name] = score
        metrics.append({
            "Модель": name, "Precision": precision_score(actual, pred, zero_division=0),
            "Recall": recall_score(actual, pred), "F1": f1_score(actual, pred),
            "ROC-AUC": roc_auc_score(actual, score),
        })
    return test, pd.DataFrame(metrics)


def temperature_experiment(df):
    """Для двух наборов признаков используем alpha из проверки по годам."""
    data = df.dropna(subset=["MaxTemp"]).sort_values(["Date", "Location"]).copy()
    data["Month"] = data.Date.dt.month
    train = data[data.Date < TEST_START]
    test = data[data.Date >= TEST_START].copy()
    metrics = []
    for features in (SHORT, FULL):
        models = {
            "Линейная": LinearRegression(),
            "LASSO": Lasso(alpha=0.0001, max_iter=10000, tol=1e-5),
            "Ridge": Ridge(alpha=100),
        }
        for name, model in models.items():
            pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
            pipeline.fit(train[features], train.MaxTemp)
            pred = pipeline.predict(test[features])
            test[f"{name}_{len(features)}"] = pred
            metrics.append({
                "Модель": name, "Признаков": len(features),
                "MAE, °C": mean_absolute_error(test.MaxTemp, pred),
                "RMSE, °C": root_mean_squared_error(test.MaxTemp, pred),
                "R²": r2_score(test.MaxTemp, pred),
            })
    return test, pd.DataFrame(metrics)


def cluster_experiment(df):
    """Для DBSCAN и метода Уорда показываем реальные метки исходной выборки."""
    sample = df.dropna(subset=["RainTomorrow"]).sample(n=3000, random_state=SEED).copy()
    prepare = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    values = prepare.fit_transform(sample[CLUSTER_FEATURES])
    sample[["PC1", "PC2"]] = PCA(n_components=2, svd_solver="full").fit_transform(values)
    models = {
        "K-Means": KMeans(n_clusters=3, n_init=10, random_state=SEED),
        "DBSCAN": DBSCAN(eps=1.8, min_samples=8),
        "Уорд": AgglomerativeClustering(n_clusters=3, linkage="ward"),
    }
    metrics = []
    for name, model in models.items():
        labels = model.fit_predict(values)
        sample[name] = labels
        keep = labels != -1
        groups = len(np.unique(labels[keep]))
        silhouette = np.nan
        if 1 < groups < keep.sum():
            silhouette = silhouette_score(values[keep], labels[keep])
        metrics.append({
            "Метод": name, "Групп": groups, "Шум, %": 100 * (1 - keep.mean()),
            "Силуэт без шума": silhouette,
            "ARI": adjusted_rand_score(sample.RainTomorrow, labels),
        })
    return sample, pd.DataFrame(metrics)


def run_experiment(task, df):
    experiments = {
        "rain": rain_experiment, "temperature": temperature_experiment,
        "clusters": cluster_experiment,
    }
    with threadpool_limits(limits=2):
        return experiments[task](df)
