"""Final held-out comparison, paired uncertainty, solver-covered errors and opponents."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .style import NAVY, COLORS, GREY, BLUE, OPPONENT_LABELS, save
from .opponent_analysis import opponent_improvements


def plot(data: dict[str, pd.DataFrame], stats: pd.DataFrame, figures: Path) -> None:
    """Export paired test intervals, absolute win rates and observed error counts."""
    evaluation = data['evaluation_results']
    table = evaluation.pivot(index='session', columns='team', values='win_rate_pct')
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    x = np.arange(len(table))
    for i, team in enumerate(['starting_baseline', 'retained_team']):
        bars = ax.bar(x + (i - .5) * .32, table[team], width=.32,
                      color=[NAVY, '#007F75'][i], label={'starting_baseline': 'Starting team', 'retained_team': 'Retained team'}[team])
        ax.bar_label(bars, labels=[f'{v:.3f}%' for v in table[team]], padding=3)
    for i, row in enumerate(table.itertuples()):
        gain = row.retained_team - row.starting_baseline
        ax.text(i, max(row.retained_team, row.starting_baseline) + 6, f'+{gain:.2f} pp', ha='center', weight='bold')
    ax.set(xticks=x, xticklabels=table.index, ylim=(0, 100), ylabel='Held-out test win rate (%)', title='Starting vs retained teams on shared test schedules')
    ax.legend(loc='lower right')
    save(fig, figures, 'win_rate_comparison')

    fig, ax = plt.subplots(figsize=(11, 3.8), layout='constrained')
    for i, row in enumerate(stats.itertuples()):
        ax.errorbar(row.gain_pp, i, xerr=[[row.gain_pp-row.lower_pp], [row.upper_pp-row.gain_pp]],
                    fmt='o', color=COLORS[i], capsize=6, ms=8)
        ax.annotate(f'+{row.gain_pp:.2f} pp [{row.lower_pp:.2f}, {row.upper_pp:.2f}]\n{row.paired_deals:,} paired deals',
                    (row.gain_pp, i), xytext=(0, 13), textcoords='offset points', ha='center', fontsize=12)
    ax.axvline(0, color=NAVY, ls='--', lw=1)
    ax.set(yticks=range(len(stats)), yticklabels=stats.session, ylim=(-.6, len(stats)-.3),
           xlabel='Retained − starting win rate (percentage points)', title='Paired improvement with approximate 95% confidence intervals')
    save(fig, figures, 'confidence_intervals')

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, layout='constrained')
    for i, (session, group) in enumerate(data['decision_errors'].groupby('session')):
        for ax, metric in zip(axes, ['mistake_rate_pct', 'solver_evaluated_decisions', 'mistaken_decisions']):
            ax.plot(group.run + 1, group[metric], 'o-', color=COLORS[i], label=session)
            ax.legend()
    axes[0].set(title='Solver-covered mistakes during fresh training-game collection', ylabel='Mistake rate (%)')
    axes[1].set_ylabel('Solver-evaluated decisions')
    axes[2].set(ylabel='Mistaken decisions', xlabel='Training run (display numbering starts at 1)')
    fig.supxlabel('Changing training trajectories and coverage; not held-out error rates. Per-model mistake counts are unavailable.', fontsize=9)
    save(fig, figures, 'decision_errors')

    test = data['opponent_results'].query("split == 'test'")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout='constrained')
    for ax, (session, group) in zip(axes, test.groupby('session')):
        table = group.pivot(index='opponent', columns='team', values='win_rate_pct')
        x = np.arange(len(table))
        for i, team in enumerate(['starting_baseline', 'retained_team']):
            ax.bar(x + (i-.5)*.35, table[team], width=.35, color=[NAVY, '#007F75'][i], label={'starting_baseline': 'Starting team', 'retained_team': 'Retained team'}[team])
        ax.set(xticks=x, xticklabels=[OPPONENT_LABELS[s] for s in table.index], ylim=(0, 105), title=session)
        ax.tick_params(axis='x', rotation=20)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Held-out win rate (%)')
    save(fig, figures, 'opponent_performance')

    improvements = opponent_improvements(data['opponent_results'])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True, layout='constrained')
    for ax, (session, group) in zip(axes, improvements.groupby('session')):
        group = group.sort_values('opponent')
        y = np.arange(len(group))
        ax.barh(y, group.improvement_pp, color='#007F75', height=.6)
        for position, row in enumerate(group.itertuples()):
            ax.annotate(f'{row.improvement_pp:+.2f} pp ({row.additional_wins:+d} wins)',
                        (row.improvement_pp, position), xytext=(5, 0), textcoords='offset points',
                        va='center', ha='left', fontsize=11)
        ax.axvline(0, color=NAVY, lw=1)
        ax.set_yticks(y, [OPPONENT_LABELS[s] for s in group.opponent])
        ax.set(title=session, xlabel='Held-out win-rate improvement (pp)')
        ax.margins(x=.65)
    fig.suptitle('Held-out improvement by opponent type', fontsize=18, weight='bold')
    fig.supxlabel('Matched opponent-type aggregates; no subgroup confidence intervals are estimated.', fontsize=11)
    save(fig, figures, 'opponent_improvement')

