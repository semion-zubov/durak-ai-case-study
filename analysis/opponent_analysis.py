"""Opponent-specific point improvements; no unsupported subgroup confidence intervals."""
import pandas as pd


def opponent_improvements(opponents: pd.DataFrame) -> pd.DataFrame:
    """Calculate signed gains and contributions from matched aggregate opponent counts.

    Contributions are signed additional wins / session total additional wins. They
    are undefined when the session total is zero and may be negative or exceed 100%.
    """
    test = opponents[opponents.split == 'test']
    keys = ['session', 'opponent']
    a = test[test.team == 'starting_baseline'][keys + ['games', 'wins', 'win_rate_pct']]
    b = test[test.team == 'retained_team'][keys + ['games', 'wins', 'win_rate_pct']]
    result = a.merge(b, on=keys, suffixes=('_starting', '_retained'), validate='one_to_one', how='outer')
    if result.isna().any().any() or (result.games_starting != result.games_retained).any():
        raise ValueError('Opponent improvement requires both teams on equally sized opponent schedules.')
    result = result.rename(columns={'games_starting': 'evaluation_games_per_team',
        'win_rate_pct_starting': 'starting_win_rate_pct', 'win_rate_pct_retained': 'retained_win_rate_pct'})
    result['improvement_pp'] = result.retained_win_rate_pct - result.starting_win_rate_pct
    result['additional_wins'] = result.wins_retained - result.wins_starting
    totals = result.groupby('session').additional_wins.transform('sum')
    result['contribution_pct'] = 100 * result.additional_wins / totals.where(totals != 0)
    return result[['session', 'opponent', 'evaluation_games_per_team', 'starting_win_rate_pct',
                   'retained_win_rate_pct', 'improvement_pp', 'additional_wins', 'contribution_pct']]
