"""Запуск из папки WeatherAUS: python -m streamlit run app.py"""

from datetime import date
from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import altair as alt
import pandas as pd
import streamlit as st

from src import weather_models as models
from src.weather_data import DATA_PATH, load_weather

st.set_page_config(page_title="WeatherAUS · Архив погоды", page_icon="🌦️", layout="wide")
ROOT = Path(__file__).resolve().parent
BLUE = "#2665D7"
TEAL = "#008779"
ORANGE = "#E4882F"
TASKS = {
    "rain": "Дождь завтра",
    "clusters": "Типы погоды",
    "temperature": "Температура",
    "archive": "Архив наблюдений",
}
ALGORITHMS = {
    "rain": models.RAIN_MODELS,
    "temperature": models.TEMP_MODELS,
    "clusters": models.CLUSTER_MODELS,
}
VARIABLES = {
    "Максимум, °C": "MaxTemp", "Минимум, °C": "MinTemp", "Осадки, мм": "Rainfall",
    "Влажность в 15:00, %": "Humidity3pm", "Ветер в 15:00, км/ч": "WindSpeed3pm",
}


DEMO = ROOT / "demo"
SOURCE = ("https://api.kaggle.com/v1/datasets/download/"
          "jsphyg/weather-dataset-rattle-package?datasetVersionNumber=2")


@st.cache_data(show_spinner="Загружаю и проверяю архив наблюдений…")
def read_data(version):
    if DATA_PATH.is_file():
        raw = DATA_PATH.read_bytes()
    else:
        with urlopen(SOURCE, timeout=30) as response:
            with ZipFile(BytesIO(response.read(10_000_000))) as archive:
                with archive.open("weatherAUS.csv") as csv:
                    raw = csv.read(15_000_000)
    if sha256(raw).hexdigest() != version:
        raise ValueError("Версия архива отличается от той, на которой рассчитаны прогнозы.")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "weatherAUS.csv"
        path.write_bytes(raw)
        return load_weather(path)[["Date", "Location", "MinTemp", "MaxTemp", "Rainfall",
                                   "Humidity3pm", "WindSpeed3pm", "RainTomorrow"]]


@st.cache_data(show_spinner=False)
def experiment(task, version):
    data = read_data(version)
    scores = pd.read_csv(DEMO / f"{task}.csv.gz", index_col="row_id")
    metrics = pd.read_json(DEMO / f"{task}.json", precise_float=True)
    return data.loc[scores.index].join(scores, validate="one_to_one"), metrics


def number(value, suffix="", digits=1):
    if pd.isna(value):
        return "Нет данных"
    return f"{value:.{digits}f}".replace(".", ",") + suffix


def result_card(title, value, detail, fact, note):
    st.html(f"""
        <section class="summary">
          <div class="overline">{escape(title)}</div>
          <div class="answer">{escape(value)}</div>
          <div class="detail">{escape(detail)}</div>
          <div class="actual">{escape(fact)}</div>
          <div class="explain">{escape(note)}</div>
        </section>""")


def draw(chart, description):
    styled = (
        chart.properties(height=193)
        .configure_view(stroke=None)
        .configure_axis(labelColor="#576B82", gridColor="#EDF1F7", domain=False,
                        labelFontSize=11, tickSize=0, labelPadding=7, title=None)
        .configure_legend(orient="bottom", title=None, labelColor="#35465D", symbolSize=95)
    )
    st.altair_chart(styled, width="stretch", theme=None, alt=description)


def date_axis():
    return alt.X("День:O", sort=None, axis=alt.Axis(labelAngle=0, labelOverlap=True))


def rain_view(row, history, model, left, right):
    threshold = 0 if model == "LinearSVC" else 0.5
    positive = row[model] > threshold
    actual = row.RainTomorrow == "Yes"
    target = row.Date + pd.Timedelta(days=1)
    if model == "LinearSVC":
        detail = "Оценка SVM " + number(row[model], digits=2) + " · порог 0"
        title = "Оценка SVM по дням"
        column = "Оценка"
    else:
        detail = "Вероятность дождя " + number(row[model] * 100, "%")
        title = "Вероятность дождя, %"
        column = "Вероятность, %"
    with left:
        result_card(
            f"Прогноз на {target:%d.%m.%Y}", "Дождь" if positive else "Без дождя", detail,
            "По архиву был дождь" if actual else "По архиву без дождя",
            "Прогноз совпал с фактом" if actual == positive else "Модель ошиблась в этот день",
        )
    with right:
        st.markdown(f"**{title}**")
        chart_df = pd.DataFrame({
            "День": history.Date.dt.strftime("%d.%m"),
            column: history[model] if model == "LinearSVC" else history[model] * 100,
            "Факт завтра": history.RainTomorrow.map({"Yes": "Дождь", "No": "Без дождя"}),
        })
        scale = alt.Scale(zero=True) if model == "LinearSVC" else alt.Scale(domain=[0, 100])
        bars = alt.Chart(chart_df).mark_bar(cornerRadiusEnd=4, size=20).encode(
            x=date_axis(), y=alt.Y(f"{column}:Q", scale=scale),
            color=alt.Color("Факт завтра:N", scale=alt.Scale(
                domain=["Дождь", "Без дождя"], range=[BLUE, "#AABFD9"])),
            tooltip=["День:O", alt.Tooltip(f"{column}:Q", format=".2f"), "Факт завтра:N"],
        )
        line = alt.Chart(pd.DataFrame({"limit": [threshold * 100]})).mark_rule(
            color="#586A82", strokeDash=[4, 4]
        ).encode(y="limit:Q")
        draw(bars + line, title)
        st.caption("По горизонтали — даты наблюдений. Цвет показывает погоду на следующий день, пунктир — порог модели.")


def temperature_view(row, history, model, count, left, right):
    key = f"{model}_{count}"
    with left:
        result_card(
            "Максимум за выбранный день", number(row[key], " °C"),
            f"{model} · {count} признаков",
            "Измерено " + number(row.MaxTemp, " °C"),
            "Ошибка " + number(abs(row.MaxTemp - row[key]), " °C", 2),
        )
    with right:
        st.markdown("**Максимальная температура, °C**")
        plot = pd.DataFrame({
            "День": history.Date.dt.strftime("%d.%m"),
            "Модель": history[key], "Измерено": history.MaxTemp,
        }).melt(id_vars="День", var_name="Источник", value_name="°C")
        lines = alt.Chart(plot).mark_line(point=True, strokeWidth=2.5).encode(
            x=date_axis(), y=alt.Y("°C:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("Источник:N", scale=alt.Scale(
                domain=["Модель", "Измерено"], range=[BLUE, ORANGE])),
            tooltip=["День:O", "Источник:N", alt.Tooltip("°C:Q", format=".2f")],
        )
        draw(lines, "Сопоставление модели и наблюдений")
        st.caption("11 признаков учитывают замеры в 15:00 и максимальный порыв ветра. В наборе из 7 эти четыре признака исключены.")


def cluster_view(row, data, model, left, right):
    label = int(row[model])
    group = data[data[model] == label]
    rainy = group.RainTomorrow.eq("Yes").mean()
    if label == -1:
        title = "Вне групп"
        description = "DBSCAN отметил этот день как шум"
    else:
        title = f"Группа {label}"
        description = f"{len(group)} из {len(data)} наблюдений"
    with left:
        result_card(
            f"{model} · Похожие дни", title, description,
            "Средний максимум " + number(group.MaxTemp.mean(), " °C"),
            "На следующий день дождь шёл в " + number(100 * rainy, "%") + " случаев",
        )
    with right:
        st.markdown("**Группы погодных условий**")
        chart_df = data[["PC1", "PC2", "Location", "Date"]].copy()
        chart_df["Группа"] = data[model].map(lambda n: "Шум" if n == -1 else f"Группа {n}")
        colors = {"Группа 0": BLUE, "Группа 1": TEAL, "Группа 2": ORANGE, "Шум": "#A7B3C4"}
        domain = sorted(chart_df["Группа"].unique())
        dots = alt.Chart(chart_df).mark_circle(size=16, opacity=0.48).encode(
            x="PC1:Q", y="PC2:Q",
            color=alt.Color("Группа:N", scale=alt.Scale(domain=domain, range=[colors[g] for g in domain])),
            tooltip=[alt.Tooltip("Location:N", title="Станция"),
                     alt.Tooltip("Date:T", title="Дата", format="%d.%m.%Y"), "Группа:N"],
        )
        selected = alt.Chart(chart_df.loc[[row.name]]).mark_point(
            size=220, strokeWidth=3, stroke="#102545", fill="#FFFFFF", opacity=1,
        ).encode(x="PC1:Q", y="PC2:Q")
        draw(dots + selected, "Погодные группы на двух осях PCA")
        st.caption("Кольцо отмечает выбранный день. PCA показывает 12 признаков на двух осях. Доступны даты из выборки второй лабораторной.")
    if model == "DBSCAN":
        st.caption("Шум — наблюдения вне плотных групп. Малую группу из 11 дней нужно интерпретировать осторожно.")


def archive_view(row, series, variable, length, left, right):
    column = VARIABLES[variable]
    dates = pd.date_range(end=row.Date, periods=length)
    values = series.set_index("Date")[column].reindex(dates)
    unit = variable.split(", ")[-1]
    with left:
        result_card(
            variable, number(row[column], " " + unit), row.Date.strftime("%d.%m.%Y"),
            "Среднее " + number(values.mean(), " " + unit),
            f"Дней с измерениями за период: {values.count()} из {length}",
        )
    with right:
        st.markdown(f"**{variable} за {length} дней**")
        if not values.notna().any():
            st.info("У этой станции за период нет измерений выбранного показателя.")
            return
        chart_df = pd.DataFrame({"Дата": dates, "Значение": values.to_numpy()})
        base = alt.Chart(chart_df)
        chart = base.mark_bar(color=BLUE) if column == "Rainfall" else base.mark_line(
            point=length <= 30, color=BLUE, strokeWidth=2.5,
        )
        draw(chart.encode(
            x=alt.X("Дата:T", axis=alt.Axis(format="%d.%m", tickCount=7)),
            y=alt.Y("Значение:Q", scale=alt.Scale(zero=column == "Rainfall")),
            tooltip=[alt.Tooltip("Дата:T", format="%d.%m.%Y"), "Значение:Q"],
        ), variable)
        st.caption("Среднее рассчитано только по дням с измерениями.")


def main():
    st.html(ROOT / "style.css")
    st.html("""<div class="mast"><div class="brand"><i></i>Weather<span>AUS</span></div>
        <div class="subtitle">Погода Австралии · Исторические данные</div></div>""")
    task = st.segmented_control("Раздел", list(TASKS), default="rain", required=True,
                                format_func=TASKS.get, label_visibility="collapsed",
                                width="stretch", key="task")
    try:
        version = (DEMO / "archive.sha256").read_text(encoding="ascii").strip()
        if task == "archive":
            data = read_data(version)
        else:
            data, metrics = experiment(task, version)
    except (BadZipFile, OSError, KeyError, ValueError) as exc:
        st.error(f"Не удалось загрузить архив или результаты моделей. {exc}")
        if st.button("Повторить загрузку"):
            st.rerun()
        st.stop()

    controls = st.columns(4 if task in ("temperature", "archive") else 3)
    locations = sorted(data.Location.unique())
    station = controls[0].selectbox("Метеостанция", locations, key="location",
                                    index=locations.index("Sydney"), icon=":material/location_on:")
    series = data[data.Location == station].sort_values("Date")
    days = series.Date.dt.date.tolist()
    default = min(days, key=lambda day: abs(day - date(2016, 8, 3)))
    day = controls[1].selectbox("Дата наблюдения", days, index=days.index(default),
                               format_func=lambda d: d.strftime("%d.%m.%Y"),
                               icon=":material/calendar_today:", key=f"day_{task}_{station}")
    row = series[series.Date == pd.Timestamp(day)].iloc[0]
    history = series[series.Date <= row.Date].tail(14)
    if task == "archive":
        variable = controls[2].selectbox("Показатель", list(VARIABLES))
        length = controls[3].selectbox("Период, дней", [14, 30, 90], index=1)
    else:
        model = controls[2].selectbox("Алгоритм", ALGORITHMS[task], key=f"model_{task}")
    if task == "temperature":
        count = controls[3].selectbox("Число признаков", [11, 7])

    left, right = st.columns([0.38, 0.62], gap="medium")
    with right:
        panel = st.container(border=True)
    if task == "rain":
        rain_view(row, history, model, left, panel)
    elif task == "temperature":
        temperature_view(row, history, model, count, left, panel)
    elif task == "clusters":
        cluster_view(row, data, model, left, panel)
    else:
        archive_view(row, series, variable, length, left, panel)

    st.markdown(f"**{station} · Измерения за {day:%d.%m.%Y}**")
    fields = [
        ("Минимум", "MinTemp", " °C"), ("Максимум", "MaxTemp", " °C"),
        ("Осадки", "Rainfall", " мм"), ("Влажность в 15:00", "Humidity3pm", "%"),
        ("Ветер в 15:00", "WindSpeed3pm", " км/ч"),
    ]
    for column, (label, field, unit) in zip(st.columns(len(fields)), fields):
        column.metric(label, number(row[field], unit, 0 if field in ("Humidity3pm", "WindSpeed3pm") else 1))
    if task != "archive":
        with st.expander("Сравнить алгоритмы"):
            if task == "clusters":
                st.caption("Все методы используют одни и те же 3 000 дней. Силуэт считается без шума, ARI отражает совпадение групп с метками дождя.")
            else:
                st.caption(f"Здесь показаны результаты по всем станциям с 01.01.2016 по {data.Date.max():%d.%m.%Y}. Для обучения использованы более ранние даты.")
            st.dataframe(metrics.round(4), hide_index=True, width="stretch")
            if task == "rain":
                st.caption("Precision — доля верных предупреждений, Recall — доля замеченных дождей. LinearSVC выдаёт оценку относительно нуля, у неё нет шкалы вероятности.")
            elif task == "temperature":
                st.caption("MAE — средняя абсолютная ошибка в градусах. Чем она меньше, тем точнее оценка.")


    st.caption("Архив за 2007–2017 годы · [Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package) "
               "· © Commonwealth of Australia, Bureau of Meteorology · Graham Williams, Rattle · Joe Young")
    st.caption("Результаты моделей рассчитаны заранее по историческим данным. "
               "[Код и методика на GitHub](https://github.com/parlakachyaren-create/WeatherAUS)")


if __name__ == "__main__":
    main()
