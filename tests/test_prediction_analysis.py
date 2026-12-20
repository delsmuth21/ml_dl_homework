"""Validation and distribution statistics for uploaded prediction CSVs."""

import numpy as np
import pandas as pd
import pytest
from mlops_project.prediction_analysis import (
    read_prediction_csv, prepare_predictions, prediction_summary,
    quality_metrics, compare_samples, histogram_percentages,
)


def sample(values):
    return prepare_predictions(pd.DataFrame({'prediction': values}))


def test_read_bom_csv_and_custom_columns():
    frame = read_prediction_csv('\ufeffestimate,actual\n10,12\n20,18\n'.encode())
    ready = prepare_predictions(frame, 'estimate', 'actual')
    assert ready.columns.tolist() == ['prediction', 'y_true']
    assert quality_metrics(ready)['MAE'] == 2


@pytest.mark.parametrize('content', [b'', b'prediction\n', b'\xff'])
def test_bad_csv_rejected(content):
    with pytest.raises(ValueError):
        read_prediction_csv(content)


@pytest.mark.parametrize('values', [[1, np.nan], [1, np.inf], ['bad', '2']])
def test_invalid_prediction_values_rejected(values):
    with pytest.raises(ValueError):
        sample(values)


def test_missing_prediction_column():
    with pytest.raises(ValueError, match='столбец предсказаний'):
        prepare_predictions(pd.DataFrame({'other': [1]}))


def test_target_must_be_separate():
    with pytest.raises(ValueError, match='разных столбцах'):
        prepare_predictions(pd.DataFrame({'prediction': [1]}), 'prediction', 'prediction')


def test_summary_and_optional_labels():
    ready = sample([10, 20, 30])
    stats = prediction_summary(ready)
    assert stats['Количество'] == 3
    assert stats['Среднее'] == stats['Медиана'] == 20
    assert quality_metrics(ready) is None


def test_quality_uses_only_labeled_rows():
    ready = prepare_predictions(pd.DataFrame({'prediction': [10, 20, 30],
                                             'y_true': [11, np.nan, 25]}), target_column='y_true')
    metrics = quality_metrics(ready)
    assert metrics['Размеченных строк'] == 2
    assert metrics['MAE'] == 3
    assert metrics['RMSE'] == pytest.approx(np.sqrt(13))


@pytest.mark.parametrize('truth', [[5], [5, 5], [np.nan, np.nan]])
def test_undefined_r2_and_missing_labels(truth):
    ready = prepare_predictions(pd.DataFrame({'prediction': [4]*len(truth),
                                             'y_true': truth}), target_column='y_true')
    metrics = quality_metrics(ready)
    assert metrics is None if all(pd.isna(truth)) else metrics['R²'] is None


def test_identical_and_shifted_distributions():
    baseline = sample([10, 20, 30])
    same = compare_samples(baseline, baseline)
    assert same['ks_distance'] == same['wasserstein_distance'] == 0
    shifted = compare_samples(baseline, sample([20, 30, 40]))
    assert shifted['mean_delta'] == shifted['median_delta'] == 10
    assert shifted['wasserstein_distance'] == 10
    assert shifted['ks_distance'] == pytest.approx(1/3)


def test_histograms_normalized_for_unequal_sample_sizes():
    edges, left, right = histogram_percentages(sample([10, 20]), sample([10, 10, 20, 20]), bins=2)
    assert len(edges) == 3
    np.testing.assert_allclose(left, right)
    assert left.sum() == right.sum() == pytest.approx(100)
