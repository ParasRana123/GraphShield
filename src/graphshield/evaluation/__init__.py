"""Evaluation metrics, diagnostic plots, and unified benchmark runner."""

from .benchmark import run_full_benchmark
from .metrics import compute_classification_metrics, results_to_markdown_table
from .plots import (
    plot_confusion_matrix_grid,
    plot_fraud_subgraph,
    plot_model_comparison,
    plot_pr_curves,
    plot_training_curves,
)

__all__ = [
    "compute_classification_metrics",
    "results_to_markdown_table",
    "run_full_benchmark",
    "plot_pr_curves",
    "plot_model_comparison",
    "plot_confusion_matrix_grid",
    "plot_training_curves",
    "plot_fraud_subgraph",
]
