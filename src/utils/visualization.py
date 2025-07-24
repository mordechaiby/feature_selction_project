"""
Visualization utilities for the feature selection system.

This module provides plotting and visualization functions for
feature selection results, performance metrics, and data analysis.
"""

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set default style
plt.style.use("default")
sns.set_palette("husl")

# Suppress warnings
warnings.filterwarnings("ignore")


def plot_feature_importance(
    importance_scores: pd.Series,
    title: str = "Feature Importance",
    top_n: int = 20,
    figsize: Tuple[int, int] = (12, 8),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot feature importance scores.

    Args:
        importance_scores: Series with feature names as index and importance as values
        title: Plot title
        top_n: Number of top features to show
        figsize: Figure size
        save_path: Path to save the plot

    Returns:
        Matplotlib figure
    """
    # Get top N features
    top_features = importance_scores.nlargest(top_n)

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Create horizontal bar plot
    bars = ax.barh(range(len(top_features)), top_features.values)

    # Customize plot
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features.index)
    ax.set_xlabel("Importance Score")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)

    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars, top_features.values)):
        ax.text(value + 0.01 * max(top_features.values), i, f"{value:.3f}", va="center", fontsize=9)

    # Invert y-axis to show highest importance at top
    ax.invert_yaxis()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_selection_results(
    results: Dict[str, Any],
    title: str = "Feature Selection Results",
    figsize: Tuple[int, int] = (14, 10),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot feature selection results showing before/after feature counts.

    Args:
        results: Dictionary with selector names as keys and results as values
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot

    Returns:
        Matplotlib figure
    """
    # Extract data
    selectors = list(results.keys())
    original_features = [results[s].get("original_features", 0) for s in selectors]
    selected_features = [results[s].get("selected_features", 0) for s in selectors]

    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Plot 1: Feature counts comparison
    x = np.arange(len(selectors))
    width = 0.35

    bars1 = ax1.bar(x - width / 2, original_features, width, label="Original Features", alpha=0.8)
    bars2 = ax1.bar(x + width / 2, selected_features, width, label="Selected Features", alpha=0.8)

    ax1.set_xlabel("Selector")
    ax1.set_ylabel("Number of Features")
    ax1.set_title("Feature Count Comparison")
    ax1.set_xticks(x)
    ax1.set_xticklabels(selectors, rotation=45, ha="right")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{int(height)}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    # Plot 2: Feature reduction percentage
    reduction_pct = [
        (orig - sel) / orig * 100 if orig > 0 else 0
        for orig, sel in zip(original_features, selected_features)
    ]

    bars3 = ax2.bar(selectors, reduction_pct, alpha=0.8, color="coral")
    ax2.set_xlabel("Selector")
    ax2.set_ylabel("Feature Reduction (%)")
    ax2.set_title("Feature Reduction Percentage")
    ax2.tick_params(axis="x", rotation=45)
    ax2.grid(axis="y", alpha=0.3)

    # Add value labels
    for bar, pct in zip(bars3, reduction_pct):
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_performance_metrics(
    metrics: Dict[str, Dict[str, float]],
    title: str = "Model Performance Metrics",
    figsize: Tuple[int, int] = (12, 8),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot performance metrics for different models/selectors.

    Args:
        metrics: Dictionary with model names as keys and metrics as values
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot

    Returns:
        Matplotlib figure
    """
    # Convert to DataFrame for easier plotting
    df = pd.DataFrame(metrics).T

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Create grouped bar plot
    df.plot(kind="bar", ax=ax, alpha=0.8)

    # Customize plot
    ax.set_xlabel("Model/Selector")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(title="Metrics", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # Rotate x-axis labels
    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_correlation_matrix(
    data: pd.DataFrame,
    title: str = "Feature Correlation Matrix",
    figsize: Tuple[int, int] = (12, 10),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot correlation matrix heatmap.

    Args:
        data: DataFrame with features to correlate
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot

    Returns:
        Matplotlib figure
    """
    # Calculate correlation matrix
    corr_matrix = data.corr()

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Create heatmap
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix, mask=mask, annot=True, cmap="coolwarm", center=0, square=True, fmt=".2f", ax=ax
    )

    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_memory_usage(
    memory_data: List[Dict[str, Any]],
    title: str = "Memory Usage Over Time",
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot memory usage over time.

    Args:
        memory_data: List of memory snapshots
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot

    Returns:
        Matplotlib figure
    """
    # Convert to DataFrame
    df = pd.DataFrame(memory_data)

    if df.empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(
            0.5, 0.5, "No memory data available", ha="center", va="center", transform=ax.transAxes
        )
        ax.set_title(title)
        return fig

    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)

    # Plot process memory usage
    ax1.plot(df.index, df["process_memory_mb"], label="Process Memory", marker="o", markersize=3)
    ax1.set_ylabel("Memory (MB)")
    ax1.set_title("Process Memory Usage")
    ax1.grid(alpha=0.3)
    ax1.legend()

    # Plot garbage collector objects
    ax2.plot(
        df.index, df["gc_objects"], label="GC Objects", marker="s", markersize=3, color="orange"
    )
    ax2.set_xlabel("Time Point")
    ax2.set_ylabel("Number of Objects")
    ax2.set_title("Garbage Collector Objects")
    ax2.grid(alpha=0.3)
    ax2.legend()

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_timing_results(
    timing_data: Dict[str, Dict[str, Any]],
    title: str = "Operation Timing Results",
    figsize: Tuple[int, int] = (12, 8),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot timing results for different operations.

    Args:
        timing_data: Dictionary with operation names and timing stats
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot

    Returns:
        Matplotlib figure
    """
    # Extract data
    operations = list(timing_data.keys())
    mean_times = [timing_data[op]["duration_stats"]["mean_seconds"] for op in operations]
    min_times = [timing_data[op]["duration_stats"]["min_seconds"] for op in operations]
    max_times = [timing_data[op]["duration_stats"]["max_seconds"] for op in operations]

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Create bar plot with error bars
    x = np.arange(len(operations))
    bars = ax.bar(x, mean_times, alpha=0.8)

    # Add error bars
    errors = [
        [mean - min_val for mean, min_val in zip(mean_times, min_times)],
        [max_val - mean for mean, max_val in zip(mean_times, max_times)],
    ]
    ax.errorbar(x, mean_times, yerr=errors, fmt="none", color="black", capsize=5)

    # Customize plot
    ax.set_xlabel("Operation")
    ax.set_ylabel("Time (seconds)")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(operations, rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.3)

    # Add value labels
    for bar, mean_time in zip(bars, mean_times):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{mean_time:.3f}s",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_pipeline_flow(
    pipeline_steps: List[Dict[str, Any]],
    title: str = "Pipeline Flow",
    figsize: Tuple[int, int] = (14, 8),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot pipeline flow showing feature count changes.

    Args:
        pipeline_steps: List of pipeline step results
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot

    Returns:
        Matplotlib figure
    """
    # Extract data
    step_names = [step["name"] for step in pipeline_steps]
    feature_counts = [step["output_features"] for step in pipeline_steps]

    # Add initial count if available
    if pipeline_steps and "input_features" in pipeline_steps[0]:
        step_names.insert(0, "Initial")
        feature_counts.insert(0, pipeline_steps[0]["input_features"])

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Create line plot
    ax.plot(range(len(step_names)), feature_counts, marker="o", markersize=8, linewidth=2)

    # Customize plot
    ax.set_xlabel("Pipeline Step")
    ax.set_ylabel("Number of Features")
    ax.set_title(title)
    ax.set_xticks(range(len(step_names)))
    ax.set_xticklabels(step_names, rotation=45, ha="right")
    ax.grid(alpha=0.3)

    # Add value labels
    for i, count in enumerate(feature_counts):
        ax.text(
            i,
            count + max(feature_counts) * 0.02,
            str(count),
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # Add reduction percentages
    for i in range(1, len(feature_counts)):
        reduction = (feature_counts[i - 1] - feature_counts[i]) / feature_counts[i - 1] * 100
        if reduction > 0:
            ax.annotate(
                f"-{reduction:.1f}%",
                xy=(i - 0.5, (feature_counts[i - 1] + feature_counts[i]) / 2),
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
                fontsize=9,
            )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_data_distribution(
    data: pd.DataFrame,
    columns: Optional[List[str]] = None,
    title: str = "Data Distribution",
    figsize: Tuple[int, int] = (15, 10),
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot data distribution for selected columns.

    Args:
        data: DataFrame with data to plot
        columns: List of columns to plot (None for all numeric columns)
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot

    Returns:
        Matplotlib figure
    """
    # Select columns
    if columns is None:
        columns = data.select_dtypes(include=[np.number]).columns.tolist()

    # Limit to reasonable number of columns
    columns = columns[:12]  # Max 12 columns for readability

    # Calculate subplot dimensions
    n_cols = min(4, len(columns))
    n_rows = (len(columns) + n_cols - 1) // n_cols

    # Create figure
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()

    # Plot histograms
    for i, col in enumerate(columns):
        ax = axes[i]
        data[col].hist(bins=30, ax=ax, alpha=0.7)
        ax.set_title(f"{col}")
        ax.set_ylabel("Frequency")
        ax.grid(alpha=0.3)

    # Hide unused subplots
    for i in range(len(columns), len(axes)):
        axes[i].set_visible(False)

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def create_experiment_report(
    experiment_results: Dict[str, Any],
    output_dir: str = "experiment_report",
    title: str = "Feature Selection Experiment Report",
) -> None:
    """
    Create a comprehensive experiment report with multiple visualizations.

    Args:
        experiment_results: Dictionary with experiment results
        output_dir: Directory to save the report
        title: Report title
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Plot 1: Feature selection results
    if "selection_results" in experiment_results:
        fig1 = plot_selection_results(
            experiment_results["selection_results"], title="Feature Selection Results"
        )
        fig1.savefig(output_path / "feature_selection_results.png", dpi=300, bbox_inches="tight")
        plt.close(fig1)

    # Plot 2: Performance metrics
    if "performance_metrics" in experiment_results:
        fig2 = plot_performance_metrics(
            experiment_results["performance_metrics"], title="Model Performance Metrics"
        )
        fig2.savefig(output_path / "performance_metrics.png", dpi=300, bbox_inches="tight")
        plt.close(fig2)

    # Plot 3: Timing results
    if "timing_results" in experiment_results:
        fig3 = plot_timing_results(
            experiment_results["timing_results"], title="Operation Timing Results"
        )
        fig3.savefig(output_path / "timing_results.png", dpi=300, bbox_inches="tight")
        plt.close(fig3)

    # Plot 4: Memory usage
    if "memory_usage" in experiment_results:
        fig4 = plot_memory_usage(
            experiment_results["memory_usage"], title="Memory Usage During Experiment"
        )
        fig4.savefig(output_path / "memory_usage.png", dpi=300, bbox_inches="tight")
        plt.close(fig4)

    # Plot 5: Pipeline flow
    if "pipeline_steps" in experiment_results:
        fig5 = plot_pipeline_flow(
            experiment_results["pipeline_steps"], title="Pipeline Feature Flow"
        )
        fig5.savefig(output_path / "pipeline_flow.png", dpi=300, bbox_inches="tight")
        plt.close(fig5)

    print(f"Experiment report saved to: {output_path}")


def set_plot_style(style: str = "seaborn", palette: str = "husl") -> None:
    """
    Set the plotting style and color palette.

    Args:
        style: Matplotlib style to use
        palette: Seaborn color palette to use
    """
    plt.style.use(style)
    sns.set_palette(palette)


def save_all_plots(output_dir: str = "plots") -> None:
    """
    Save all currently open plots to a directory.

    Args:
        output_dir: Directory to save plots
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Get all figure numbers
    fig_nums = plt.get_fignums()

    for i, fig_num in enumerate(fig_nums):
        fig = plt.figure(fig_num)
        fig.savefig(output_path / f"plot_{i+1}.png", dpi=300, bbox_inches="tight")

    print(f"Saved {len(fig_nums)} plots to: {output_path}")


def close_all_plots() -> None:
    """Close all matplotlib plots."""
    plt.close("all")
