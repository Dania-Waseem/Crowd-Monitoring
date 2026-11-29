"""Locate the repository folders and make the authors' modules importable.

The authors' code (baseline/SR) is imported unchanged: model, characteristic-function loss, statistical
regulariser and density-map generation all come from there, so the improved system differs from the
baseline only where it is documented.
"""
import os
import sys

IMPROVED_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(IMPROVED_DIR)
SR_DIR = os.path.join(REPO_DIR, 'baseline', 'SR')
FA_DIR = os.path.join(REPO_DIR, 'failure_analysis')
FA_RESULTS = os.path.join(FA_DIR, 'results')


def setup():
    """Put baseline/SR and failure_analysis on sys.path (idempotent)."""
    for p in (SR_DIR, FA_DIR):
        if not os.path.isdir(p):
            raise FileNotFoundError(f'expected folder not found: {p}')
        if p not in sys.path:
            sys.path.insert(0, p)


setup()
