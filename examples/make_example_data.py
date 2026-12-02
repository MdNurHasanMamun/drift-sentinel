"""Generate synthetic maintenance-model data for the drift-sentinel examples.

baseline.csv  : readings the wear model was approved on (all values synthetic).
after_rebuild.csv : readings after the press was rebuilt; vibration is lower and the model's wear estimates are off.

    python examples/make_example_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def make(n: int, seed: int, vib_mean: float, rebuilt: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vib = rng.normal(vib_mean, 0.35, n)
    temp = rng.normal(64, 3.0, n)
    load = rng.uniform(40, 95, n)
    # true wear depends on vibration, temperature, and load; after the rebuild the relationship changes
    wear = 0.8 * vib + 0.05 * (temp - 60) + 0.01 * load + rng.normal(0, 0.15, n)
    if rebuilt:
        wear = 0.3 * vib + 0.05 * (temp - 60) + 0.01 * load + rng.normal(0, 0.15, n)
    pred = 0.8 * vib + 0.05 * (temp - 60) + 0.01 * load  # the model learned the old relationship
    return pd.DataFrame({"vibration_rms": vib.round(3), "temperature_c": temp.round(2), "load_pct": load.round(1),
                         "predicted_wear": pred.round(3), "actual_wear": wear.round(3)})


if __name__ == "__main__":
    make(600, 1, 3.0, False).to_csv(HERE / "baseline.csv", index=False)
    make(200, 2, 2.1, True).to_csv(HERE / "after_rebuild.csv", index=False)
    print("wrote baseline.csv and after_rebuild.csv")
