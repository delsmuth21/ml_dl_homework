"""Exercise the dashboard and file uploads without a server or browser."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / 'app.py'


def test_demo_dashboard_runs_and_draws_two_charts():
    at = AppTest.from_file(str(APP)).run()
    assert not at.exception
    assert at.metric[0].value == '600'
    assert at.metric[3].value == '450'
    assert len(at.get('plotly_chart')) == 2
    at.sidebar.slider[0].set_value(20).run()
    assert not at.exception
    assert len(at.get('plotly_chart')) == 2


def upload_mode():
    at = AppTest.from_file(str(APP)).run()
    at.sidebar.radio[0].set_value('Загрузить CSV').run()
    assert not at.exception
    return at


def test_csv_upload_without_labels():
    at = upload_mode()
    assert any('Загрузите два CSV' in item.value for item in at.info)
    at.sidebar.file_uploader[0].set_value(('base.csv', b'prediction\n10\n20\n', 'text/csv'))
    at.sidebar.file_uploader[1].set_value(('new.csv', b'prediction\n20\n30\n40\n', 'text/csv'))
    at.run()
    assert not at.exception and not at.error
    assert at.metric[0].value == '2'
    assert at.metric[3].value == '3'
    assert len(at.get('plotly_chart')) == 2
    assert any('Истинные значения не выбраны' in item.value for item in at.info)


def test_uploaded_labels_show_quality_metrics():
    at = upload_mode()
    at.sidebar.file_uploader[0].set_value(('base.csv', b'prediction,y_true\n10,12\n20,18\n', 'text/csv'))
    at.sidebar.file_uploader[1].set_value(('new.csv', b'prediction,y_true\n20,22\n30,35\n', 'text/csv'))
    at.run()
    assert not at.exception and not at.error
    assert any('Качество на размеченных строках' in item.value for item in at.subheader)
    quality = at.dataframe[1].value
    assert quality.loc['Базовая', 'MAE'] == 2
    assert quality.loc['Новая', 'MAE'] == 3.5


def test_bad_uploaded_values_show_an_error():
    at = upload_mode()
    at.sidebar.file_uploader[0].set_value(('bad.csv', b'prediction\nwrong\n', 'text/csv'))
    at.sidebar.file_uploader[1].set_value(('new.csv', b'prediction\n20\n30\n', 'text/csv'))
    at.run()
    assert not at.exception
    assert len(at.error) == 1
    assert 'числа' in at.error[0].value
