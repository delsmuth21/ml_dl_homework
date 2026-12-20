"""Create reproducible synthetic CSV examples for the dashboard."""

from pathlib import Path
import numpy as np
import pandas as pd


def main():
    root = Path(__file__).resolve().parents[1] / 'examples'
    rng = np.random.default_rng(42)
    for name, count, level, noise in [
        ('predictions_baseline.csv', 600, 180, 18),
        ('predictions_new.csv', 450, 225, 28),
    ]:
        truth = rng.lognormal(np.log(level), .45, count)
        prediction = np.maximum(1, truth + rng.normal(0, noise, count))
        pd.DataFrame({'prediction': prediction.round(2), 'y_true': truth.round(2)}).to_csv(
            root / name, index=False)


if __name__ == '__main__':
    main()
