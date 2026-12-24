"""
Uncertainty and epistemic marker analysis utilities.

This module provides tools to measure uncertainty preservation in model outputs,
which is a key analysis dimension for our paper (responding to arXiv:2603.24472).

Metrics:
  - Epistemic marker frequency: how often the model uses hedging/uncertainty tokens
  - Response length statistics: detecting premature commitment
  - OOD gap: performance difference between in-distribution and OOD benchmarks
"""

import re
from collections import Counter
from typing import Optional

# Epistemic markers that indicate the model is expressing uncertainty
# or engaging in self-correction during reasoning
EPISTEMIC_MARKERS = [
    # Hedging / uncertainty
    "wait",
    "hmm",
    "actually",
    "let me reconsider",
    "let me think",
    "I'm not sure",
    "on second thought",
    "alternatively",
    "but wait",
    "hold on",
    # Self-correction
    "that's not right",
    "I made an error",
    "let me redo",
    "correction",
    "I was wrong",
    "mistake",
    "let me recalculate",
    "let me re-examine",
    "let me verify",
    "let me check",
    # Exploration
    "another approach",
    "what if",
    "suppose",
    "consider the case",
    "try a different",
]

# Compiled regex patterns for efficient matching
_MARKER_PATTERNS = [
    re.compile(rf"\b{re.escape(marker)}\b", re.IGNORECASE)
    for marker in EPISTEMIC_MARKERS
]


def count_epistemic_markers(text: str) -> dict[str, int]:
    """Count occurrences of epistemic markers in a text.

    Args:
        text: Model output text to analyze.

    Returns:
        Dictionary mapping marker → count.
    """
    counts = {}
    for marker, pattern in zip(EPISTEMIC_MARKERS, _MARKER_PATTERNS):
        matches = pattern.findall(text)
        if matches:
            counts[marker] = len(matches)
    return counts


def compute_epistemic_density(text: str) -> float:
    """Compute epistemic marker density (markers per 1000 tokens).

    Args:
        text: Model output text.

    Returns:
        Epistemic density score.
    """
    word_count = len(text.split())
    if word_count == 0:
        return 0.0

    total_markers = sum(count_epistemic_markers(text).values())
    return (total_markers / word_count) * 1000


def compute_batch_uncertainty_stats(
    responses: list[str],
    method_name: str = "unknown",
) -> dict[str, float]:
    """Compute uncertainty statistics for a batch of responses.

    Args:
        responses: List of model response texts.
        method_name: Name of the method for logging.

    Returns:
        Dictionary of aggregate statistics.
    """
    if not responses:
        return {}

    densities = [compute_epistemic_density(response) for response in responses]
    lengths = [len(response.split()) for response in responses]

    # Per-marker frequency across the batch
    marker_totals = Counter()
    for response in responses:
        for marker, count in count_epistemic_markers(response).items():
            marker_totals[marker] += count

    total_words = sum(lengths)
    stats = {
        f"uncertainty/{method_name}/epistemic_density_mean": sum(densities) / len(densities),
        f"uncertainty/{method_name}/epistemic_density_std": _std(densities),
        f"uncertainty/{method_name}/response_length_mean": sum(lengths) / len(lengths),
        f"uncertainty/{method_name}/response_length_std": _std(lengths),
        f"uncertainty/{method_name}/response_length_median": sorted(lengths)[len(lengths) // 2],
        f"uncertainty/{method_name}/total_epistemic_markers": sum(marker_totals.values()),
    }

    # Top-5 most frequent markers
    for marker, count in marker_totals.most_common(5):
        safe_marker = marker.replace(" ", "_")
        stats[f"uncertainty/{method_name}/marker_{safe_marker}"] = count

    return stats


def compute_ood_gap(
    in_distribution_scores: list[float],
    ood_scores: list[float],
) -> dict[str, float]:
    """Compute OOD generalization gap.

    Args:
        in_distribution_scores: Scores on in-distribution benchmark.
        ood_scores: Scores on OOD benchmark.

    Returns:
        Dictionary with gap metrics.
    """
    if not in_distribution_scores or not ood_scores:
        return {}

    id_mean = sum(in_distribution_scores) / len(in_distribution_scores)
    ood_mean = sum(ood_scores) / len(ood_scores)

    return {
        "ood/in_distribution_mean": id_mean,
        "ood/ood_mean": ood_mean,
        "ood/absolute_gap": id_mean - ood_mean,
        "ood/relative_gap": (id_mean - ood_mean) / max(id_mean, 1e-8),
    }


def _std(values: list[float]) -> float:
    """Compute standard deviation.

    Args:
        values: List of numeric values.

    Returns:
        Standard deviation.
    """
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return variance ** 0.5
