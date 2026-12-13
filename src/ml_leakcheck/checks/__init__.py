"""Runtime (dataset-level) leakage checks."""

from ml_leakcheck.checks.adversarial import check_adversarial
from ml_leakcheck.checks.overlap import check_duplicates, check_entity_overlap
from ml_leakcheck.checks.target import check_target_leakage, univariate_scores
from ml_leakcheck.checks.temporal import check_temporal_cutoff, check_temporal_folds

__all__ = [
    "check_adversarial",
    "check_duplicates",
    "check_entity_overlap",
    "check_target_leakage",
    "check_temporal_cutoff",
    "check_temporal_folds",
    "univariate_scores",
]
