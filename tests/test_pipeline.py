"""Run the entire public workflow twice and verify editorial assets remain byte-identical."""
import hashlib
import shutil
from pathlib import Path
import pandas as pd
from analysis.run_analysis import main

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_complete_pipeline_preserves_readme_and_banner(tmp_path):
    shutil.copytree(ROOT/'data', tmp_path/'data')
    for name in ['README.md','durak-banner.png']:
        shutil.copyfile(ROOT/name, tmp_path/name)
    expected = {name: digest(tmp_path/name) for name in ['README.md','durak-banner.png']}
    # No private repository, extractor, engine or original JSON is available to this root.
    for _ in range(2):
        main(tmp_path)
        assert {name: digest(tmp_path/name) for name in expected} == expected
        figures = ['training_loss','validation_performance','win_rate_comparison','stage_performance',
                   'stage_summary','decision_errors','confidence_intervals','opponent_performance','opponent_improvement']
        for name in figures:
            for extension in ['png','svg']:
                assert (tmp_path/'figures'/f'{name}.{extension}').stat().st_size > 1000
        stats = pd.read_csv(tmp_path/'reports/paired_statistics.csv')
        assert (stats.lower_pp <= stats.gain_pp).all()
        assert (stats.upper_pp >= stats.gain_pp).all()
        assert len(pd.read_csv(tmp_path/'reports/opponent_improvements.csv')) == 8
        assert (tmp_path/'reports/statistical_analysis.md').exists()
