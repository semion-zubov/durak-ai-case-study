"""Explicit public CSV validation; works with Python assertions disabled."""
from pathlib import Path
import numpy as np
import pandas as pd


COUNTS = 'games wins draws losses unfinished win_rate_pct mean_reward'
REQUIRED = {
    'sessions': 'session runs epochs training_games_per_run validation_games test_games_per_team seed championship_games_per_epoch learning_rate train_epsilon evaluation_epsilon',
    'training_history': 'session run epoch cumulative_epoch global_epoch mse mae promoted_stage',
    'validation_history': 'session run cumulative_epoch ' + COUNTS + ' promoted_stage accepted',
    'epoch_validation': 'session run epoch cumulative_epoch global_epoch ' + COUNTS,
    'stage_results': 'session run epoch cumulative_epoch global_epoch stage ' + COUNTS + ' paired_deals paired_mean_reward ci_lower ci_upper qualified promoted candidate_decisions baseline_decisions',
    'evaluation_results': 'session team ' + COUNTS,
    'paired_outcomes': 'session deal starting_game_1 starting_game_2 retained_game_1 retained_game_2',
    'decision_errors': 'session run training_games solver_evaluated_decisions mistaken_decisions mistake_rate_pct better_action_examples',
    'opponent_results': 'session split run team opponent ' + COUNTS,
    'head_to_head': 'session run ' + COUNTS,
}
KEYS = dict(sessions=['session'], training_history=['session','run','epoch'],
    validation_history=['session','run'], epoch_validation=['session','run','epoch'],
    stage_results=['session','run','epoch','stage'], evaluation_results=['session','team'],
    paired_outcomes=['session','deal'], decision_errors=['session','run'],
    opponent_results=['session','split','run','team','opponent'], head_to_head=['session','run'])
STAGES = {'ear_mid_attack','ear_mid_hit_take','ear_mid_throw_hit','ear_mid_throw_take',
          'end_attack','end_hit_take','end_throw_hit','end_throw_take'}
NULLABLE = dict(training_history={'promoted_stage'}, validation_history={'promoted_stage'},
                opponent_results={'run'}, decision_errors={'mistake_rate_pct'})


def require(condition: bool, table: str, message: str) -> None:
    """Raise a descriptive exception, including when python -O is used."""
    if not condition:
        raise ValueError(f'{table}: {message}')


def agree(a: object, b: object, table: str, message: str) -> None:
    """Compare numerical summaries with strict floating-point tolerance."""
    require(bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=1e-8, atol=1e-9)), table, message)


def validate_data(data: dict[str, pd.DataFrame]) -> None:
    """Validate schemas, missing data, keys, ranges, selections and aggregate counts."""
    text = {'session','stage','team','split','opponent','promoted_stage'}
    flags = {'accepted','qualified','promoted'}
    continuous = {'mse','mae','learning_rate','train_epsilon','evaluation_epsilon'}
    for name, columns in REQUIRED.items():
        require(name in data, name, 'missing dataset')
        frame = data[name]
        missing = set(columns.split()) - set(frame.columns)
        require(not missing, name, f'missing required columns: {sorted(missing)}')
        require(not frame.empty or name == 'head_to_head', name, 'no records')
        for column in columns.split():
            series = frame[column]
            require(column in NULLABLE.get(name,set()) or not series.isna().any(), name, f'missing values in {column}')
            if column in text:
                require(not (series.dropna().astype(str).str.strip() == '').any(), name, f'empty values in {column}')
                continue
            if column in flags:
                require(all(isinstance(v,(bool,np.bool_)) for v in series), name, f'{column} must be boolean')
                continue
            try:
                numeric = pd.to_numeric(series, errors='raise').dropna()
            except (TypeError, ValueError) as error:
                raise ValueError(f'{name}: {column} must be numeric') from error
            require(bool(np.isfinite(numeric.to_numpy(dtype=float)).all()), name, f'non-finite {column}')
            if column in {'win_rate_pct','mistake_rate_pct'}:
                require(bool(numeric.between(0,100).all()), name, f'{column} outside [0, 100]')
            elif column in {'mean_reward','paired_mean_reward'}:
                require(bool(numeric.between(-1,1).all()), name, f'{column} outside [-1, 1]')
            elif column in {'ci_lower','ci_upper'}:
                pass  # Approximate CI limits need not lie within the reward bounds.
            elif column.endswith(('game_1','game_2')):
                require(bool(numeric.isin([-1,0,1]).all()), name, f'invalid outcome encoding in {column}')
            else:
                require(bool((numeric >= 0).all()), name, f'negative {column}')
                if column not in continuous:
                    require(bool((numeric % 1 == 0).all()), name, f'{column} must contain integers')
        require(not frame.duplicated(KEYS[name]).any(), name, f'duplicate records for {KEYS[name]}')
        if set(COUNTS.split()).issubset(frame.columns) and not frame.empty:
            agree(frame.games, frame[['wins','draws','losses','unfinished']].sum(axis=1), name, 'inconsistent aggregate game counts')
            completed = frame.games - frame.unfinished
            require(bool((completed > 0).all()), name, 'no completed games')
            agree(frame.win_rate_pct, 100*frame.wins/completed, name, 'win rate disagrees with aggregate win counts')
            agree(frame.mean_reward, (frame.wins-frame.losses)/completed, name, 'mean reward disagrees with counts')
    sessions = set(data['sessions'].session)
    for name in REQUIRED:
        actual = set(data[name].session)
        require(actual.issubset(sessions) if name=='head_to_head' else actual==sessions,
                name, 'session consistency mismatch (missing or unexpected sessions)')
    history, stages, val = data['training_history'], data['stage_results'], data['validation_history']
    epoch_keys = ['session','run','epoch']
    for name in ['stage_results','epoch_validation']:
        require(set(map(tuple,data[name][epoch_keys].to_numpy())) == set(map(tuple,history[epoch_keys].to_numpy())), name, 'epoch coverage disagrees with training history')
        aligned = data[name].merge(history[epoch_keys+['cumulative_epoch','global_epoch']],
                                  on=epoch_keys, suffixes=('', '_history'), validate='many_to_one')
        for column in ['cumulative_epoch','global_epoch']:
            agree(aligned[column], aligned[column+'_history'], name, f'{column} disagrees with training history')
    for key, group in stages.groupby(epoch_keys):
        require(len(group)==8 and set(group.stage)==STAGES, 'stage_results', f'expected eight models per epoch: {key}')
        promoted = group[group.promoted]
        require(len(promoted)<=1 and bool(promoted.qualified.all()), 'stage_results', f'invalid promotion records: {key}')
        recorded = history.set_index(epoch_keys).loc[key,'promoted_stage']
        actual = None if promoted.empty else promoted.iloc[0].stage
        require((pd.isna(recorded) and actual is None) or recorded==actual, 'stage_results', 'promotion disagrees with training history')
    require(bool((stages.ci_lower<=stages.ci_upper).all()), 'stage_results', 'incorrect confidence interval ordering')
    require(bool(((stages.paired_mean_reward>=stages.ci_lower)&(stages.paired_mean_reward<=stages.ci_upper)).all()), 'stage_results', 'paired mean outside confidence interval')
    require(not (stages.promoted & (stages.ci_lower<=0)).any(), 'stage_results', 'promoted stage has no positive confidence interval')
    agree(stages.games,2*stages.paired_deals,'stage_results','games must equal twice paired deals')
    run_keys = ['session','run']
    for name in ['validation_history','decision_errors']:
        require(set(map(tuple,data[name][run_keys].to_numpy()))==set(map(tuple,history[run_keys].to_numpy())), name, 'run coverage disagrees with history')
    for session,group in history.groupby('session'):
        meta = data['sessions'].set_index('session').loc[session]
        require(len(group)==meta.epochs and group.run.nunique()==meta.runs,'training_history','session run/epoch counts disagree')
        require(group.sort_values(['run','epoch']).cumulative_epoch.tolist()==list(range(1,len(group)+1)), 'training_history','non-contiguous cumulative epochs')
        for _,run in group.groupby('run'):
            require(sorted(run.epoch)==list(range(1,len(run)+1)), 'training_history','non-contiguous local epochs')
    for row in val.itertuples():
        run = history[(history.session==row.session)&(history.run==row.run)]
        promoted = run.promoted_stage.dropna().tolist()
        require(len(promoted)<=1 and bool(row.accepted)==bool(promoted),'validation_history','accepted flag disagrees with promotions')
        require(row.promoted_stage==promoted[0] if promoted else pd.isna(row.promoted_stage),'validation_history','promoted stage disagrees with history')
        endpoint = data['epoch_validation'].query('session == @row.session and run == @row.run').sort_values('epoch').iloc[-1]
        agree(row.cumulative_epoch, endpoint.cumulative_epoch, 'validation_history','incorrect final epoch')
        for column in COUNTS.split():
            agree(getattr(row,column),endpoint[column],'validation_history',f'run endpoint {column} disagrees with epoch validation')
    for session,group in data['paired_outcomes'].groupby('session'):
        rows = data['evaluation_results'].query('session == @session')
        require(len(rows)==2 and set(rows.team)=={'starting_baseline','retained_team'},'evaluation_results','expected starting and retained teams per session')
        for team,prefix in [('starting_baseline','starting'),('retained_team','retained')]:
            outcomes = group[[f'{prefix}_game_1',f'{prefix}_game_2']].to_numpy().ravel()
            record = rows.set_index('team').loc[team]
            for value,column in [(1,'wins'),(0,'draws'),(-1,'losses')]:
                agree((outcomes==value).sum(),record[column],'evaluation_results',f'aggregate {column} disagree with individual outcomes')
            agree(len(outcomes),record.games,'evaluation_results','individual outcome count mismatch')
            agree(record.games,data['sessions'].set_index('session').loc[session,'test_games_per_team'],'evaluation_results','test size disagrees with session metadata')
            agree(record.unfinished,0,'evaluation_results','paired test requires complete games')
    errors = data['decision_errors']; known = errors.solver_evaluated_decisions>0
    require(not (errors.mistaken_decisions>errors.solver_evaluated_decisions).any(),'decision_errors','mistakes exceed solver-covered decisions')
    agree(errors.loc[known,'mistake_rate_pct'],100*errors.loc[known,'mistaken_decisions']/errors.loc[known,'solver_evaluated_decisions'],'decision_errors','mistake rate disagrees with counts')
    require(errors.loc[~known,'mistake_rate_pct'].isna().all(),'decision_errors','zero coverage requires missing mistake rate')
    opponents=data['opponent_results']
    require(set(opponents.opponent).issubset({'heuristic','other_models','simple','random'}),'opponent_results','unknown opponent type')
    require(set(opponents.split).issubset({'training','validation','test'}),'opponent_results','unknown split')
    require(opponents.loc[opponents.split!='test','run'].notna().all() and opponents.loc[opponents.split=='test','run'].isna().all(),'opponent_results','incorrect missing run identifiers')
    for split, team, reference in [('validation','retained_team',val),('training','learner',errors)]:
        subset = opponents[opponents.split==split]
        require(set(subset.team)=={team},'opponent_results',f'incorrect team in {split}')
        require(set(map(tuple,subset[run_keys].to_numpy()))==set(map(tuple,reference[run_keys].to_numpy())),
                'opponent_results',f'{split} run coverage disagrees with reference')
        for row in reference.itertuples():
            group=subset[(subset.session==row.session)&(subset.run==row.run)]
            if split=='training':
                agree(group.games.sum(),row.training_games,'opponent_results','training collection counts disagree')
            else:
                for column in ['games','wins','draws','losses','unfinished']:
                    agree(group[column].sum(),getattr(row,column),'opponent_results','validation counts disagree')
    for row in data['evaluation_results'].itertuples():
        subset=opponents[(opponents.session==row.session)&(opponents.split=='test')&(opponents.team==row.team)]
        for column in ['games','wins','draws','losses','unfinished']:
            agree(subset[column].sum(),getattr(row,column),'opponent_results','test subgroup totals disagree with aggregates')


def load_data(root: Path) -> dict[str, pd.DataFrame]:
    """Load required public tables with contextual read/validation errors."""
    data={}
    for name in REQUIRED:
        try:
            data[name]=pd.read_csv(root/'data'/f'{name}.csv')
        except (OSError,pd.errors.ParserError,pd.errors.EmptyDataError) as error:
            raise ValueError(f'{name}: unable to read required CSV ({type(error).__name__})') from error
    validate_data(data)
    return data
