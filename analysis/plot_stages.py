"""Specialised-stage paired reward comparisons; never label them full-game win rates."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from .style import NAVY, BLUE, TURQUOISE, STAGE_LABELS, save


def summary(stages: pd.DataFrame) -> pd.DataFrame:
    """All eight stages are tested each epoch; promotion frequency uses that denominator."""
    result = stages.groupby(['session', 'stage'], sort=True).agg(
        attempts=('promoted', 'size'), qualifications=('qualified', 'sum'),
        promotions=('promoted', 'sum'), average_paired_reward=('paired_mean_reward', 'mean')).reset_index()
    result['promotion_frequency'] = result.promotions / result.attempts
    return result


def plot(data: dict[str, pd.DataFrame], figures: Path) -> None:
    """Export zero-centred reward heatmaps and descriptive promotion summaries."""
    stages = data['stage_results']
    stage_order = sorted(stages.stage.unique())
    bound = max(float(stages.paired_mean_reward.abs().max()), .001)
    cmap = LinearSegmentedColormap.from_list('paired', [NAVY, '#FFFFFF', '#007F75'])
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), layout='constrained')
    for ax, (session, group) in zip(axes, stages.groupby('session', sort=True)):
        table = group.pivot(index='stage', columns='cumulative_epoch', values='paired_mean_reward').reindex(stage_order)
        im = ax.imshow(np.ma.masked_invalid(table.to_numpy()), aspect='auto', cmap=cmap,
                       norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound), interpolation='nearest')
        for row in group[group.promoted].itertuples():
            ax.plot(table.columns.get_loc(row.cumulative_epoch), stage_order.index(row.stage), '*',
                    color=NAVY, markeredgecolor='white', markeredgewidth=1.5, ms=17)
        ax.set_yticks(range(len(stage_order)), [STAGE_LABELS[s] for s in stage_order])
        ax.set_xticks(range(len(table.columns)), table.columns)
        ax.set(title=f'{session}: specialised-stage reward (stars = promoted)', xlabel='Cumulative training epoch')
        ax.grid(False)
    fig.colorbar(im, ax=axes, label='Candidate − baseline: mean paired reward', shrink=.85)
    save(fig, figures, 'stage_performance')

    totals = summary(stages)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout='constrained')
    for i, (session, group) in enumerate(totals.groupby('session')):
        y = np.arange(len(group)) + (i - .5) * .35
        axes[0].barh(y, group.promotions, height=.35, label=session, color=[NAVY, '#007F75'][i])
        axes[1].plot(group.average_paired_reward, np.arange(len(group)), 'o', label=session, color=[NAVY, '#007F75'][i])
    for ax in axes:
        ax.set_yticks(range(len(stage_order)), [STAGE_LABELS[s] for s in stage_order])
        ax.legend()
    axes[0].set(xlabel='Actual promotions', title='Promotion counts (all attempts in CSV)')
    axes[1].axvline(0, color=NAVY, lw=1)
    axes[1].set(xlabel='Average paired reward across attempts', title='Descriptive average; changing matchups')
    save(fig, figures, 'stage_summary')
