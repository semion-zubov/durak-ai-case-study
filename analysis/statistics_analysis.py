"""Paired win-rate improvement with one independent unit per two-game deal."""
from __future__ import annotations

import numpy as np
import pandas as pd


def paired_differences(outcomes: pd.DataFrame) -> np.ndarray:
    """Return retained-minus-starting two-game mean win indicators, in percentage points.

    Draw/loss are both zero win indicators. Reject unfinished/missing outcomes rather
    than treating them as losses. Row pairing must be established during extraction.
    """
    columns = ['starting_game_1', 'starting_game_2', 'retained_game_1', 'retained_game_2']
    a = outcomes[columns].to_numpy(dtype=float)
    if not np.isin(a, [-1, 0, 1]).all():
        raise ValueError('Expected complete outcomes encoded -1/0/1; missing values are not imputed.')
    wins = (a == 1).astype(float)
    return (wins[:, 2:].mean(axis=1) - wins[:, :2].mean(axis=1)) * 100


def normal_interval(differences: np.ndarray) -> dict[str, float | int]:
    """Sample SD (ddof=1), SE and normal-approximation 95% CI over independent deals."""
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('At least two finite deal differences are required.')
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    se = sd / np.sqrt(len(values))
    return dict(paired_deals=len(values), gain_pp=mean, sample_sd_pp=sd,
                standard_error_pp=se, lower_pp=mean - 1.96 * se, upper_pp=mean + 1.96 * se)


def statistics_table(paired: pd.DataFrame) -> pd.DataFrame:
    """Compute each session separately; never pool sequential training sessions."""
    return pd.DataFrame([dict(session=session, **normal_interval(paired_differences(group)))
                         for session, group in paired.groupby('session', sort=True)])
