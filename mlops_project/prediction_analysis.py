"""Read and compare prediction samples without loading a model."""

from io import BytesIO
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance


MAX_BYTES = 10 * 1024 * 1024
MAX_ROWS = 100000


def read_prediction_csv(content: bytes) -> pd.DataFrame:
    if not content or len(content) > MAX_BYTES:
        raise ValueError('Нужен непустой CSV размером не более 10 МБ.')
    try:
        frame = pd.read_csv(BytesIO(content), encoding='utf-8-sig')
    except (ValueError, UnicodeError, pd.errors.ParserError) as error:
        raise ValueError('Не удалось прочитать CSV. Используйте UTF-8 и запятые.') from error
    if frame.empty or len(frame) > MAX_ROWS:
        raise ValueError(f'В CSV должно быть от 1 до {MAX_ROWS} строк.')
    return frame


def prepare_predictions(frame, prediction_column='prediction', target_column=None):
    if frame.empty:
        raise ValueError('Выборка пуста.')
    if prediction_column not in frame:
        raise ValueError('Не найден столбец предсказаний.')
    if target_column == prediction_column:
        raise ValueError('Прогноз и истинное значение должны быть в разных столбцах.')
    try:
        values = pd.to_numeric(frame[prediction_column], errors='raise').astype(float)
    except (ValueError, TypeError) as error:
        raise ValueError('Столбец предсказаний должен содержать числа.') from error
    if not np.isfinite(values).all():
        raise ValueError('В предсказаниях есть пропуски или бесконечные значения.')
    result = pd.DataFrame({'prediction': values.to_numpy()})
    if target_column is not None:
        if target_column not in frame:
            raise ValueError('Не найден столбец истинных значений.')
        try:
            targets = pd.to_numeric(frame[target_column], errors='raise').astype(float)
        except (ValueError, TypeError) as error:
            raise ValueError('Истинные значения должны быть числами; пропуски допустимы.') from error
        if np.isinf(targets).any():
            raise ValueError('В истинных значениях есть бесконечность.')
        result['y_true'] = targets.to_numpy()
    return result


def prediction_summary(frame):
    values = frame['prediction']
    return {
        'Количество': len(values), 'Среднее': float(values.mean()),
        'Медиана': float(values.median()), 'Стандартное отклонение': float(values.std(ddof=0)),
        'Минимум': float(values.min()), '5-й процентиль': float(values.quantile(.05)),
        '95-й процентиль': float(values.quantile(.95)), 'Максимум': float(values.max()),
    }


def quality_metrics(frame):
    if 'y_true' not in frame:
        return None
    pairs = frame.dropna(subset=['y_true'])
    if pairs.empty:
        return None
    truth = pairs['y_true'].to_numpy()
    residual = truth - pairs['prediction'].to_numpy()
    total_variation = np.sum((truth - truth.mean()) ** 2)
    return {
        'Размеченных строк': len(pairs),
        'MAE': float(np.abs(residual).mean()),
        'RMSE': float(np.sqrt(np.mean(residual ** 2))),
        'R²': (float(1 - np.sum(residual ** 2) / total_variation)
               if len(pairs) > 1 and total_variation > 0 else None),
    }


def compare_samples(baseline, candidate):
    left, right = baseline['prediction'].to_numpy(), candidate['prediction'].to_numpy()
    return {
        'mean_delta': float(right.mean() - left.mean()),
        'median_delta': float(np.median(right) - np.median(left)),
        'ks_distance': float(ks_2samp(left, right).statistic),
        'wasserstein_distance': float(wasserstein_distance(left, right)),
    }


def histogram_percentages(baseline, candidate, bins=30):
    left, right = baseline['prediction'].to_numpy(), candidate['prediction'].to_numpy()
    edges = np.histogram_bin_edges(np.concatenate([left, right]), bins=bins)
    return edges, np.histogram(left, bins=edges)[0] * 100 / len(left), np.histogram(right, bins=edges)[0] * 100 / len(right)
