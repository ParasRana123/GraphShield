"""Real-world Elliptic Bitcoin experiment suite and diagnostic plotting."""

from .elliptic_suite import run_elliptic_experiments
from .plots import (
    plot_ablation_study,
    plot_elliptic_baselines,
    plot_elliptic_pr_curves,
    plot_generalization_gap,
    plot_imbalance_thresholds,
    plot_scalability_benchmark,
    plot_temporal_drift,
)

__all__ = [
    "run_elliptic_experiments",
    "plot_elliptic_baselines",
    "plot_elliptic_pr_curves",
    "plot_ablation_study",
    "plot_temporal_drift",
    "plot_imbalance_thresholds",
    "plot_generalization_gap",
    "plot_scalability_benchmark",
]
