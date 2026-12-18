"""Independent numerical tests for deal-level pairing and saved-data consistency."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from analysis.statistics_analysis import paired_differences, normal_interval, statistics_table
from analysis.prepare_data import load_data

ROOT = Path(__file__).resolve().parents[1]


def test_draws_are_not_half_wins_and_deals_are_units():
    frame = pd.DataFrame(dict(starting_game_1=[1, 0], starting_game_2=[0, -1],
                              retained_game_1=[0, 1], retained_game_2=[1, 1]))
    differences = paired_differences(frame)
    np.testing.assert_array_equal(differences, [0, 100])
    result = normal_interval(differences)
    assert result['paired_deals'] == 2
    assert result['gain_pp'] == 50
    assert result['sample_sd_pp'] == pytest.approx(np.sqrt(5000))
    assert result['standard_error_pp'] == pytest.approx(50)
    assert result['lower_pp'] == pytest.approx(-48)
    assert result['upper_pp'] == pytest.approx(148)


def test_missing_outcomes_are_rejected():
    frame = pd.DataFrame(dict(starting_game_1=[np.nan], starting_game_2=[0], retained_game_1=[1], retained_game_2=[0]))
    with pytest.raises(ValueError):
        paired_differences(frame)
    with pytest.raises(ValueError):
        normal_interval(np.array([1.0]))


def test_constant_effect_and_team_reversal():
    result = normal_interval(np.array([50., 50., 50.]))
    assert result['standard_error_pp'] == 0
    assert result['lower_pp'] == result['upper_pp'] == 50
    a = normal_interval(np.array([-50., 0., 100.]))
    b = normal_interval(np.array([50., 0., -100.]))
    assert a['gain_pp'] == pytest.approx(-b['gain_pp'])
    assert a['lower_pp'] == pytest.approx(-b['upper_pp'])


def test_published_check_values_from_original_request():
    data = load_data(ROOT)
    results = statistics_table(data['paired_outcomes']).set_index('session')
    # Independent acceptance values, not used to generate results or figures.
    for session, deals, gain, lower, upper in [('2026-11-14', 5000, 3.35, 2.16, 4.54), ('2026-11-19', 10000, 3.19, 2.40, 3.98)]:
        row = results.loc[session]
        assert row.paired_deals == deals
        assert row.gain_pp == pytest.approx(gain)
        assert row.lower_pp == pytest.approx(lower, abs=.005)
        assert row.upper_pp == pytest.approx(upper, abs=.005)
        evaluation = data['evaluation_results'].query('session == @session').set_index('team')
        assert row.gain_pp == pytest.approx(evaluation.loc['retained_team', 'win_rate_pct'] - evaluation.loc['starting_baseline', 'win_rate_pct'])


def test_promotions_and_summary_have_consistent_denominators():
    data = load_data(ROOT)
    stages = data['stage_results']
    assert (stages.groupby(['session', 'run', 'epoch']).size() == 8).all()
    assert (stages.groupby(['session', 'run', 'epoch']).promoted.sum() <= 1).all()
    assert stages.loc[stages.promoted, 'qualified'].all()
    assert not data['paired_outcomes'].duplicated(['session', 'deal']).any()
