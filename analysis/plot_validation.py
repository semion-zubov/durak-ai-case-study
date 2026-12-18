"""Retained-team monitoring results; these are not held-out test measurements."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from .style import COLORS, save


def plot(data: dict[str, pd.DataFrame], figures: Path) -> None:
    """Export run-level retained-team validation, with explicit session boundaries."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout='constrained')
    offset = 0
    for i, (session, group) in enumerate(data['validation_history'].groupby('session', sort=True)):
        x = group.run + offset + 1
        for ax, metric in zip(axes, ['win_rate_pct', 'mean_reward']):
            ax.plot(x, group[metric], 'o-', color=COLORS[i], label=session)
            promoted = group.promoted_stage.notna()
            ax.scatter(x[promoted], group.loc[promoted, metric], marker='*', s=130,
                       color=COLORS[i], edgecolor='white', zorder=4)
            ax.legend()
        offset += len(group)
        if i == 0:
            for ax in axes:
                ax.axvline(offset + .5, color='#07162E', ls='--', lw=1)
    axes[0].set(title='Retained-team validation monitoring after each run', ylabel='Validation win rate (%)')
    axes[1].set(ylabel='Validation mean reward', xlabel='Sequential run (display numbering starts at 1)')
    fig.supxlabel('Stars: promotion in this run. Dashed line: session boundary. Validation is not held-out testing.', fontsize=9)
    save(fig, figures, 'validation_performance')
