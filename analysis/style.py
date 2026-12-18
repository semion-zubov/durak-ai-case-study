"""Consistent accessible scientific figure styling and export."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAVY, TURQUOISE, BLUE, GREY = '#07162E', '#00C9B7', '#357ABD', '#94A3B8'
COLORS = (NAVY, '#007F75')
STAGE_LABELS = {
    'ear_mid_attack': 'Attack · deck present',
    'ear_mid_hit_take': 'Defend or take · deck present',
    'ear_mid_throw_hit': 'Throw after defence · deck present',
    'ear_mid_throw_take': 'Throw after take · deck present',
    'end_attack': 'Attack · deck empty',
    'end_hit_take': 'Defend or take · deck empty',
    'end_throw_hit': 'Throw after defence · deck empty',
    'end_throw_take': 'Throw after take · deck empty',
}
OPPONENT_LABELS = {'heuristic': 'Heuristic', 'other_models': 'Frozen model teams', 'simple': 'Simple', 'random': 'Random'}


def configure() -> None:
    """Set shared styling; dark teal provides readable contrast on white."""
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13, 'axes.titlesize': 16,
        'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 12, 'legend.fontsize': 11,
        'axes.labelcolor': NAVY, 'text.color': NAVY, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .18,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'svg.hashsalt': 'durak-case-study'})


def save(fig: plt.Figure, directory: Path, name: str) -> None:
    """Export both 300-DPI PNG and vector SVG with no source-path metadata."""
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f'{name}.png', dpi=300, bbox_inches='tight', metadata={'Software': 'Durak public analysis'})
    fig.savefig(directory / f'{name}.svg', bbox_inches='tight', metadata={'Date': None, 'Creator': 'Durak public analysis'})
    plt.close(fig)
