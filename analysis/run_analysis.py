"""Regenerate the public case study from sanitised CSVs only."""
from __future__ import annotations
import argparse
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
from .prepare_data import load_data
from .statistics_analysis import statistics_table
from .style import configure
from . import plot_training, plot_validation, plot_stages, plot_evaluation
from .reporting import write_reports


def main(root: Path | None = None) -> None:
    """Generate figures and statistical reports without accessing private inputs."""
    root = root or Path(__file__).resolve().parents[1]
    configure()
    data = load_data(root)
    stats = statistics_table(data['paired_outcomes'])
    figures = root / 'figures'
    plot_training.plot(data, figures)
    plot_validation.plot(data, figures)
    plot_stages.plot(data, figures)
    plot_evaluation.plot(data, stats, figures)
    write_reports(data, stats, root)
    environment = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__)
    (root / 'reports' / 'environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
    print(stats.to_string(index=False))
    print('Generated figures and statistical reports from public CSVs only.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    main(parser.parse_args().root)
