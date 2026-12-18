"""Real-table mutations test validation failures without manufacturing experimental results."""
from pathlib import Path
import pandas as pd
import pytest
from analysis.prepare_data import load_data, validate_data
from analysis.opponent_analysis import opponent_improvements

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def valid_data():
    return load_data(ROOT)


@pytest.fixture
def data(valid_data):
    return {name: frame.copy(deep=True) for name, frame in valid_data.items()}


def test_invalid_outcome_values(data):
    data['paired_outcomes'].loc[0, 'retained_game_1'] = 2
    with pytest.raises(ValueError, match='invalid outcome encoding'):
        validate_data(data)


def test_duplicate_deals(data):
    frame = data['paired_outcomes']
    data['paired_outcomes'] = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match='duplicate records'):
        validate_data(data)


def test_missing_session(data):
    frame = data['evaluation_results']
    data['evaluation_results'] = frame[frame.session != frame.session.iloc[0]]
    with pytest.raises(ValueError, match='session consistency'):
        validate_data(data)


def test_missing_required_column(data):
    data['training_history'] = data['training_history'].drop(columns='mse')
    with pytest.raises(ValueError, match='missing required columns.*mse'):
        validate_data(data)


def test_incorrect_aggregate_wins(data):
    # Keep the aggregate self-consistent so validation must compare with individual outcomes.
    frame = data['evaluation_results']
    frame.loc[0, 'wins'] += 1
    frame.loc[0, 'losses'] -= 1
    frame.loc[0, 'win_rate_pct'] = 100 * frame.loc[0, 'wins'] / frame.loc[0, 'games']
    frame.loc[0, 'mean_reward'] = (frame.loc[0, 'wins']-frame.loc[0, 'losses'])/frame.loc[0, 'games']
    with pytest.raises(ValueError, match='aggregate wins disagree with individual outcomes'):
        validate_data(data)


def test_invalid_promotion(data):
    frame = data['stage_results']
    frame.loc[frame.promoted, 'qualified'] = False
    with pytest.raises(ValueError, match='invalid promotion'):
        validate_data(data)


def test_promotion_disagrees_with_history(data):
    frame = data['training_history']
    index = frame[frame.promoted_stage.notna()].index[0]
    frame.loc[index, 'promoted_stage'] = 'not_a_stage'
    with pytest.raises(ValueError, match='promotion disagrees'):
        validate_data(data)


def test_incorrect_ci_order(data):
    frame = data['stage_results']
    frame.loc[0, 'ci_lower'] = frame.loc[0, 'ci_upper'] + .1
    with pytest.raises(ValueError, match='confidence interval ordering'):
        validate_data(data)


def test_missing_values(data):
    data['training_history'].loc[0, 'mse'] = float('nan')
    with pytest.raises(ValueError, match='missing values in mse'):
        validate_data(data)


def test_out_of_range_win_rate(data):
    data['evaluation_results'].loc[0, 'win_rate_pct'] = 101
    with pytest.raises(ValueError, match='outside'):
        validate_data(data)


def test_missing_model_in_epoch(data):
    data['stage_results'] = data['stage_results'].iloc[1:]
    with pytest.raises(ValueError, match='eight models per epoch'):
        validate_data(data)


def test_opponent_contributions(data):
    result = opponent_improvements(data['opponent_results'])
    for session, group in result.groupby('session'):
        aggregate = data['evaluation_results'].query('session == @session').set_index('team')
        expected = aggregate.loc['retained_team','wins'] - aggregate.loc['starting_baseline','wins']
        assert group.additional_wins.sum() == expected
        assert group.contribution_pct.sum() == pytest.approx(100)
        assert (group.evaluation_games_per_team > 0).all()


def test_zero_total_contribution_is_missing(data):
    frame = data['opponent_results'].copy()
    for index, row in frame[frame.team == 'retained_team'].iterrows():
        if row['split'] != 'test':
            continue
        start = frame[(frame.session == row.session) & (frame.opponent == row.opponent) &
                      (frame.split == 'test') & (frame.team == 'starting_baseline')].iloc[0]
        frame.loc[index, ['wins','win_rate_pct']] = start[['wins','win_rate_pct']].to_numpy()
    assert opponent_improvements(frame).contribution_pct.isna().all()
