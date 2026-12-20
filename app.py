"""Local dashboard for comparing two CSV files with predictions."""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mlops_project.prediction_analysis import (
    read_prediction_csv, prepare_predictions, prediction_summary,
    quality_metrics, compare_samples, histogram_percentages,
)


ROOT = Path(__file__).resolve().parent
COLORS = {'Базовая': '#397b93', 'Новая': '#c56b54'}


def select_columns(frame, title, prefix):
    columns = list(frame.columns)
    suggested = next((name for name in ('prediction', 'predictions', 'y_pred') if name in columns), columns[0])
    with st.sidebar.expander(title, expanded=True):
        prediction = st.selectbox('Столбец предсказаний', columns,
                                  index=columns.index(suggested), key=prefix + '_prediction')
        targets = ['Нет меток'] + [name for name in columns if name != prediction]
        target = st.selectbox('Истинные значения', targets,
                             index=targets.index('y_true') if 'y_true' in targets else 0,
                             key=prefix + '_target')
    return prepare_predictions(frame, prediction, None if target == 'Нет меток' else target)


def render():
    st.set_page_config(page_title='Анализ предсказаний', page_icon='📊', layout='wide')
    st.title('Анализ предсказаний цены жилья')
    st.caption('Сравнение базовой и новой выборок по распределению прогнозов')
    source = st.sidebar.radio('Данные', ['Демонстрационные данные', 'Загрузить CSV'], key='source')
    bins = st.sidebar.slider('Число интервалов гистограммы', 10, 60, 30, key='bins')
    if source == 'Демонстрационные данные':
        st.info('Синтетические данные для проверки интерфейса. Они не относятся к объявлениям курса.')
        contents = [(ROOT / 'examples' / name).read_bytes() for name in
                    ('predictions_baseline.csv', 'predictions_new.csv')]
    else:
        st.sidebar.caption('CSV в UTF-8, разделитель - запятая. Достаточно столбца prediction; y_true необязателен.')
        base_file = st.sidebar.file_uploader('Базовая выборка', type='csv', key='base_file')
        new_file = st.sidebar.file_uploader('Новая выборка', type='csv', key='new_file')
        if base_file is None or new_file is None:
            st.info('Загрузите два CSV для сравнения. Размер каждого файла - до 10 МБ.')
            st.stop()
        contents = [base_file.getvalue(), new_file.getvalue()]
    try:
        baseline = select_columns(read_prediction_csv(contents[0]), 'Базовая выборка', 'base')
        candidate = select_columns(read_prediction_csv(contents[1]), 'Новая выборка', 'new')
    except ValueError as error:
        st.error(str(error))
        st.stop()

    frames = {'Базовая': baseline, 'Новая': candidate}
    summaries = {name: prediction_summary(frame) for name, frame in frames.items()}
    for column, (name, summary) in zip(st.columns(2), summaries.items()):
        with column:
            st.subheader(name + ' выборка')
            a, b, c = st.columns(3)
            a.metric('Объектов', str(summary['Количество']))
            b.metric('Средний прогноз', f"{summary['Среднее']:.2f}")
            c.metric('Медиана', f"{summary['Медиана']:.2f}")

    change = compare_samples(baseline, candidate)
    a, b, c = st.columns(3)
    a.metric('Изменение среднего', f"{change['mean_delta']:+.2f}")
    b.metric('Расстояние Вассерштейна', f"{change['wasserstein_distance']:.2f}")
    c.metric('Расстояние Колмогорова-Смирнова', f"{change['ks_distance']:.3f}")
    st.caption('Среднее и расстояние Вассерштейна - в единицах price. Расстояние Колмогорова-Смирнова - от 0 до 1. Изменение распределения само по себе не означает ухудшение качества модели.')

    edges, base_hist, new_hist = histogram_percentages(baseline, candidate, bins)
    histogram = go.Figure()
    for (name, _), percentages in zip(frames.items(), (base_hist, new_hist)):
        histogram.add_bar(x=(edges[:-1] + edges[1:]) / 2, y=percentages,
                          width=np.diff(edges), name=name, marker_color=COLORS[name], opacity=.65)
    histogram.update_layout(title='Распределение предсказаний', barmode='overlay',
                            xaxis_title='Прогноз price', yaxis_title='Доля объектов, %',
                            template='plotly_white', margin=dict(l=20, r=20, t=55, b=35))
    ecdf = go.Figure()
    for name, frame in frames.items():
        values = np.sort(frame['prediction'].to_numpy())
        ecdf.add_scatter(x=values, y=np.arange(1, len(values) + 1) / len(values),
                         mode='lines', name=name, line=dict(color=COLORS[name], shape='hv'))
    ecdf.update_layout(title='Накопленная доля объектов', xaxis_title='Прогноз price',
                       yaxis_title='Доля прогнозов не выше указанного значения',
                       template='plotly_white', margin=dict(l=20, r=20, t=55, b=35))
    left, right = st.columns(2)
    left.plotly_chart(histogram, width='stretch')
    right.plotly_chart(ecdf, width='stretch')
    st.caption('Для гистограмм используются общие границы интервалов. Доли нормированы отдельно, поэтому выборки разного размера можно сравнивать.')

    st.subheader('Сводная статистика')
    summary_frame = pd.DataFrame(summaries).round(2)
    st.dataframe(summary_frame, width='stretch')
    st.download_button('Скачать статистику CSV', summary_frame.to_csv().encode('utf-8-sig'),
                       file_name='prediction_summary.csv', mime='text/csv')
    quality = {name: result for name, frame in frames.items() if (result := quality_metrics(frame)) is not None}
    if quality:
        st.subheader('Качество на размеченных строках')
        st.dataframe(pd.DataFrame(quality).T.round(4), width='stretch')
        st.caption('Метрики рассчитаны только по строкам с y_true. R² не определён для одной строки или постоянной целевой переменной. Без меток качество модели оценить нельзя.')
    else:
        st.info('Истинные значения не выбраны или отсутствуют. Показаны распределения и статистики прогнозов.')
    with st.expander('Первые строки выборок'):
        for name, frame in frames.items():
            st.write(name)
            st.dataframe(frame.head(10), width='stretch')


if __name__ == '__main__':
    render()
