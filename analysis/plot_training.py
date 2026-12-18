"""Training losses: raw observations, fresh-batch boundaries and actual promotions."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from .style import COLORS, GREY, save


def plot(data: dict[str, pd.DataFrame], figures: Path) -> None:
    """Export both losses without connecting successive fresh batches."""
    history = data['training_history']
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout='constrained')
    for i, (session, group) in enumerate(history.groupby('session', sort=True)):
        for ax, metric in zip(axes, ['mse', 'mae']):
            # Lines are confined to one batch/run, never across session boundaries.
            for _, run in group.groupby('run'):
                ax.plot(run.global_epoch, run[metric], color=COLORS[i], marker='o', ms=4, lw=1.5)
                ax.axvline(run.global_epoch.min() - .5, color=GREY, lw=.5, ls=':')
            ax.plot([], [], color=COLORS[i], marker='o', label=session)
            promoted = group[group.promoted_stage.notna()]
            ax.scatter(promoted.global_epoch, promoted[metric], marker='*', s=160,
                       facecolor=COLORS[i], edgecolor='white', linewidth=.8, zorder=4)
            ax.set_ylabel(metric.upper())
            ax.legend(loc='best')
    boundary = history.groupby('session').global_epoch.max().iloc[0] + .5
    for ax in axes:
        ax.axvline(boundary, color='#07162E', ls='--', lw=1)
    axes[0].set_title('Training prediction error on successive fresh game batches')
    axes[1].set_xlabel('Cumulative training epoch across sequential sessions')
    fig.supxlabel('Dotted lines: fresh-batch run starts. Stars: actual promotions. Lines connect only the same batch.', fontsize=9)
    save(fig, figures, 'training_loss')
