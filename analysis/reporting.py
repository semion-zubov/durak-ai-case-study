"""Generate numerical findings and explicit limits from public CSVs."""
from pathlib import Path
import json
import pandas as pd
from .plot_stages import summary
from .opponent_analysis import opponent_improvements
from .style import STAGE_LABELS, OPPONENT_LABELS


def markdown_table(frame: pd.DataFrame) -> str:
    """Render without the optional tabulate dependency; preserve explicit missing values."""
    columns = list(frame.columns)
    def cell(value: object) -> str:
        if pd.isna(value):
            return 'Not recorded'
        return str(value).replace('|', '/')
    return '\n'.join(['| ' + ' | '.join(columns) + ' |',
        '| ' + ' | '.join(['---'] * len(columns)) + ' |',
        *['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in frame.itertuples(index=False, name=None)]])


AVAILABILITY = [
    ('Validation loss per epoch', 'Not supported', 'Epoch records contain retained-team win rate and reward, not validation MSE/MAE. Need held-out target/prediction losses.'),
    ('Individual opponent types', 'Supported', 'Training, validation and final test aggregate games, outcomes and rewards by four opponent types. Per-deal opponent labels are absent from JSON, preventing opponent-specific paired CIs.'),
    ('Performance by decision phase', 'Partially supported', 'Stage championships provide phase-specific paired reward, qualification and promotion. Need labelled decisions/outcomes for standalone phase accuracy.'),
    ('Early-game versus endgame', 'Partially supported', 'Stage identifiers distinguish deck-present and deck-empty comparisons; not equivalent to independent full-game policies or per-phase test errors.'),
    ('Promotion stability', 'Partially supported', 'Chronological qualifications and promotions are recorded. Need repeated independent seeds/schedules and rollback evaluations for robust stability claims.'),
    ('Training efficiency', 'Partially supported', 'Games per batch, epoch counts and championship budgets are recorded. Wall-clock time, hardware and per-stage batch sizes are not.'),
    ('Decision error reduction', 'Partially supported', 'Solver-covered collection counts are available per run. Fresh trajectories, exploration and changing coverage preclude controlled before/after generalisation claims.'),
    ('Head-to-head validation', 'Supported', 'Available for promotion events; absent elsewhere. Selection-dependent and not the independent final test.'),
    ('Training loss vs validation performance', 'Partially supported', 'Epoch-aligned records permit descriptive inspection. Reused validation schedules and fresh training batches confound causal interpretation; no independent convergence claim.'),
    ('Mistakes by individual model', 'Not supported', 'No stage-labelled mistaken-decision counts. Stage candidate_decisions and better-action examples are not per-model errors.'),
    ('Recalculate stage reward CIs', 'Not supported', 'Saved aggregate intervals are available, but underlying stage per-deal rewards are absent in these JSONs.'),
]


def write_reports(data: dict[str, pd.DataFrame], stats: pd.DataFrame, root: Path) -> None:
    """Regenerate statistical reports only; never edit README or branding assets."""
    reports = root / 'reports'
    reports.mkdir(exist_ok=True)
    stages = summary(data['stage_results'])
    stages.to_csv(root / 'data' / 'stage_summary.csv', index=False)
    stats.to_csv(reports / 'paired_statistics.csv', index=False)
    improvements = opponent_improvements(data['opponent_results'])
    improvements.to_csv(reports / 'opponent_improvements.csv', index=False)
    stage_display = stages.assign(stage=stages.stage.map(STAGE_LABELS)).rename(columns={
        'session':'Session','stage':'Specialisation','attempts':'Attempts','qualifications':'Qualified',
        'promotions':'Promoted','average_paired_reward':'Average paired reward','promotion_frequency':'Promotion frequency'})
    evidence_path = root / 'data' / 'schedule_overlap.json'
    evidence = json.loads(evidence_path.read_text(encoding='utf-8')) if evidence_path.exists() else None
    overlap_text = ('No schedule inspection evidence is supplied; cross-session independence cannot be assumed.'
        if evidence is None else
        f"Saved schedule inspection compared {evidence['compared_prefix_deals']:,} deals. "
        f"Identical initial states: {evidence['initial_states_equal']:,}; identical draw-pile orders: {evidence['draw_piles_equal']:,}; "
        f"matching opponent-type labels: {evidence['opponent_type_equal']:,}; matching model-slot labels: {evidence['opponent_alias_equal']:,}; "
        f"matching game seeds: {evidence['game_seeds_equal']:,}. "
        f"Outcome agreement at the shared positions is {evidence['prefix_outcome_agreement']:.1%}. "
        'These sessions reuse a complete test-schedule prefix. Matching model-slot labels do not imply matching opponent weights: '
        f"{evidence['identical_original_opponent_teams']} of {evidence['original_opponent_teams_compared']} frozen opponent teams were byte-identical across sessions. "
        'The retained-to-starting focal-team hand-off was byte-identical for all eight networks. '
        'The same seeded generation sequence creates deals independently of requested total count; increasing that count preserves the prefix. '
        'Opponent-slot sampling also retains the prefix when slot ordering is unchanged, as the saved schedules confirm here. '
        'This verifies shared evaluation inputs, not independent samples between sessions. '
        'Opponent-weight changes affect model-opponent games, but some non-model-opponent outcomes differ too. '
        'The stored records do not isolate every source of residual difference (including as-run implementation, policy execution or numeric/tie behaviour); no single causal explanation is established. '
        'Only aggregate overlap counts and provenance hashes are public; game states, draw orders, source code and opponent weights remain private.')
    comparisons = data['evaluation_results'].pivot(index='session', columns='team', values='win_rate_pct').reset_index()
    comparisons['gain_pp'] = comparisons.retained_team - comparisons.starting_baseline
    counts = data['training_history'].groupby('session').agg(epochs=('epoch', 'size'), promotions=('promoted_stage', 'count')).reset_index()
    budgets = data['sessions'].merge(
        data['decision_errors'].groupby('session', as_index=False).training_games.sum(), on='session')
    lines = ['# Statistical analysis', '', '## Observed held-out improvements', '',
             markdown_table(comparisons.rename(columns={'session':'Session','starting_baseline':'Starting win %',
                 'retained_team':'Retained win %','gain_pp':'Gain (pp)'}).round(5)), '',
             markdown_table(stats.rename(columns={'session':'Session','paired_deals':'Paired deals',
                 'gain_pp':'Gain (pp)','sample_sd_pp':'Sample SD (pp)','standard_error_pp':'SE (pp)',
                 'lower_pp':'Lower 95% (pp)','upper_pp':'Upper 95% (pp)'}).round(6)), '',
             'Win rates use completed games; these saved test records contain no unfinished games. A draw or loss contributes zero to the win indicator.', '',
             '## Pairing and uncertainty', '',
             'Both teams used an identical fixed held-out deal/opponent schedule within each session. The evaluator appends the unswapped game followed by the swapped game for each deal, preserving draw order. Consecutive outcome pairs were verified against that evaluator and the repository protocol description. Raw JSON does not contain deal IDs or opponent-assignment IDs; pairing cannot be independently re-established from outcomes alone. The sanitised deal index preserves the verified ordering.', '',
             'For each deal, average the two differences between retained and starting win indicators, then multiply by 100. Sample SD uses ddof=1; SE = SD / sqrt(number of deals). The reported interval is mean ± 1.96 × SE. Both intervals exclude zero under this protocol. A 95% confidence procedure covers the fixed-comparison population improvement in approximately 95% of repeated independent samples under its assumptions; it is not a 95% probability statement about this realised interval.', '',
             'Intervals describe paired improvements, not absolute team win rates. Independence is assumed between sampled deals; pairing handles dependence between the two games within a deal. Fixed teams and opponent mixture are treated as given: training-seed variability, opponent-population uncertainty, and model-selection uncertainty are not included.', '',
             'The second session has more paired deals and a different observed SD. SE depends on both quantities; its narrower interval is not evidence that the second training procedure is superior. Interval overlap alone is not a formal between-session test.', '',
             '## Training, validation and stage selection', '', markdown_table(counts), '',
             'Each run introduces a fresh collected game batch; unsuccessful epochs reuse that batch. Learner weights and optimizer progress persist within the original session. A qualified stage has a positive approximate paired reward interval; at most one qualified stage is promoted. The retained team changes only at actual promotions. Repeated stage comparisons and choosing the strongest qualified stage create selection optimism; nominal stage CIs are not simultaneous multiple-comparison guarantees.', '',
             'Training MSE/MAE measure prediction error on the current batch, not generalisation. Do not interpret jumps between fresh batches as convergence or divergence. Retained-team validation is monitoring on a reused schedule and does not veto a qualified promotion. Final held-out tests are separate from those selection comparisons; they were not used for promotion according to the recorded protocol.', '',
             '## Recorded experiment budgets', '',
             markdown_table(budgets[['session', 'runs', 'epochs', 'training_games', 'validation_games',
                 'test_games_per_team', 'championship_games_per_epoch']]), '',
             'Training games are summed across fresh run collections, not multiplied by epochs. Championship budget is per evaluated epoch; final-test games are per team. These counts do not measure wall-clock efficiency.', '',
             '## Stage promotion summary', '',
             markdown_table(stage_display.round(6)), '',
             'Attempts count every recorded stage comparison, including repeats within a run. Promotion frequency is actual promotions / attempts, not qualifications / attempts. The eight stages are tested each epoch, but at most one is promoted.', '',
             '## Sequential-session interpretation', '',
             'The retained eight checkpoints from 14 November initialised the 19 November session. This is a continuation, not an independent training replicate. Direct schedule inspection supersedes the earlier uncertainty about test overlap; the shared prefix and changed opponent weights must be considered when interpreting different headline rates.', '',
             '## Evaluation schedule overlap', '', overlap_text, '',
             'The later session changes both fresh-game volume and championship evaluation budget. No controlled experiment isolates the causal effect of more data. The two session gains cannot establish that either training procedure is statistically superior.', '',
             '## Decision errors', '',
             'The denominator is the number of unique collection decision states for which solver-labelled actions were available, counted within each game. A mistaken decision has at least one solver-evaluated alternative strictly better than the chosen action. better_action_examples counts alternative action examples and can exceed mistaken decisions. Coverage is primarily solver-covered endgame collection, with training exploration; it is not all decisions or held-out test error. The data does not attribute mistakes to individual networks.', '',
             '## Opponents and external validity', '',
             'The configured collection mixture contains heuristic, frozen model teams, simple and random opponents. Realised proportions vary and are reported in opponent_results.csv. Test aggregates support opponent-stratified win rates, but the JSON lacks per-deal opponent assignments for subgroup paired intervals. Results apply to these fixed schedules and opponent mixtures, not arbitrary opponents, game variants or deployment conditions.', '',
             'Only two selected training sessions and one seed per session are available. Earlier experiment-selection history is not recorded here; potential reporting/selection bias remains. Better evidence requires independent repeated training seeds, additional opponent populations and preregistered held-out comparisons.', '',
             '## Improvement by opponent type', '',
             markdown_table(improvements.assign(opponent=improvements.opponent.map(OPPONENT_LABELS)).rename(columns={'opponent':'Opponent type', 'evaluation_games_per_team':'Games per team',
                 'starting_win_rate_pct':'Starting win %', 'retained_win_rate_pct':'Retained win %', 'improvement_pp':'Gain (pp)',
                 'additional_wins':'Additional wins', 'contribution_pct':'Contribution (%)'}).round(5)), '',
             'Contributions divide each signed additional-win count by the session total additional wins. They sum to 100% when the total is nonzero; negative contributions and values above 100% are possible. A zero total gives an undefined (missing) contribution. These are aggregate point estimates, without subgroup paired confidence intervals. Public outcome rows lack opponent labels even though assignments were inspected privately.', '',
             '![Opponent-specific improvements](../figures/opponent_improvement.png)', '',
             '## Supplementary figures', '',
             '![Validation monitoring](../figures/validation_performance.png)', '',
             '![Stage reward heatmaps](../figures/stage_performance.png)', '',
             '![Stage selection summary](../figures/stage_summary.png)', '',
             '![Solver-covered collection errors](../figures/decision_errors.png)', '',
             '![Absolute opponent win rates](../figures/opponent_performance.png)', '',
             '## Supported analyses and missing records', '',
             markdown_table(pd.DataFrame(AVAILABILITY, columns=['Analysis', 'Support', 'Evidence / records needed'])), '',
             'Missing observations remain empty CSV cells or absent records; none are interpolated or synthesised. Head-to-head rows only exist where recorded. Optional bootstrap analysis was not performed; the published intervals use the requested normal approximation.', '',
             '## Reproducibility and provenance', '',
             'Numerical results above are regenerated from sanitised CSVs. provenance.json records hashes of the privately read JSON/Markdown sources and the number of successful Markdown checks. The public package intentionally cannot reconstruct game-engine evaluations, weights or raw training. It reproduces analysis of the saved observations only.', '']
    (reports / 'statistical_analysis.md').write_text('\n'.join(lines), encoding='utf-8')
