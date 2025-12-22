"""
Visualization Utilities for Qdrant Showcase.

This module provides functions for creating visualizations to demonstrate
Qdrant features in the classroom presentation.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from qdrant_client.http.models import ScoredPoint


# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def plot_memory_comparison(
    vector_count: int,
    vector_dim: int,
    show_binary: bool = True
) -> None:
    """
    Visualize memory usage comparison between different quantization methods.

    Args:
        vector_count: Number of vectors in the collection
        vector_dim: Dimension of each vector
        show_binary: Whether to include binary quantization
    """
    # Calculate memory usage in MB
    full_precision = vector_count * vector_dim * 4 / (1024**2)  # float32 = 4 bytes
    scalar_quant = vector_count * vector_dim * 1 / (1024**2)  # int8 = 1 byte
    binary_quant = vector_count * vector_dim / 8 / (1024**2)  # 1 bit = 0.125 bytes

    # Prepare data
    if show_binary:
        methods = ['Full Precision\n(float32)', 'Scalar Quant\n(int8)', 'Binary Quant\n(1-bit)']
        memory = [full_precision, scalar_quant, binary_quant]
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    else:
        methods = ['Full Precision\n(float32)', 'Scalar Quant\n(int8)']
        memory = [full_precision, scalar_quant]
        colors = ['#FF6B6B', '#4ECDC4']

    # Create bar plot
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(methods, memory, color=colors, edgecolor='black', linewidth=1.5)

    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        percentage = (height / full_precision * 100)
        ax.text(
            bar.get_x() + bar.get_width() / 2.,
            height,
            f'{height:.1f} MB\n({percentage:.0f}%)',
            ha='center',
            va='bottom',
            fontsize=11,
            fontweight='bold'
        )

    ax.set_ylabel('Memory Usage (MB)', fontsize=12, fontweight='bold')
    ax.set_title(
        f'Memory Comparison for {vector_count:,} Vectors ({vector_dim}D)',
        fontsize=14,
        fontweight='bold',
        pad=20
    )

    # Add compression ratios as annotations
    if show_binary:
        compression_ratios = [
            "1x (baseline)",
            f"{full_precision/scalar_quant:.1f}x smaller",
            f"{full_precision/binary_quant:.1f}x smaller"
        ]
    else:
        compression_ratios = [
            "1x (baseline)",
            f"{full_precision/scalar_quant:.1f}x smaller"
        ]

    for i, (bar, ratio) in enumerate(zip(bars, compression_ratios)):
        ax.text(
            bar.get_x() + bar.get_width() / 2.,
            -max(memory) * 0.05,
            ratio,
            ha='center',
            va='top',
            fontsize=10,
            style='italic'
        )

    plt.tight_layout()
    plt.show()


def plot_search_results(
    results: List[ScoredPoint],
    query: str,
    top_k: int = 5,
    show_scores: bool = True
) -> None:
    """
    Visualize search results with scores.

    Args:
        results: List of scored points from Qdrant search
        query: The search query
        top_k: Number of results to display
        show_scores: Whether to show similarity scores
    """
    # Extract data
    titles = []
    scores = []

    for i, result in enumerate(results[:top_k]):
        payload = result.payload
        title = payload.get('title', f'Result {i+1}')
        titles.append(title if len(title) < 60 else title[:57] + '...')
        scores.append(result.score)

    # Create horizontal bar chart
    fig, ax = plt.subplots(figsize=(12, max(6, len(titles) * 0.8)))

    y_pos = np.arange(len(titles))
    bars = ax.barh(y_pos, scores, color='#4ECDC4', edgecolor='black', linewidth=1)

    # Add score labels
    if show_scores:
        for i, (bar, score) in enumerate(zip(bars, scores)):
            ax.text(
                score + 0.01,
                bar.get_y() + bar.get_height() / 2,
                f'{score:.3f}',
                va='center',
                fontsize=10,
                fontweight='bold'
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(titles, fontsize=10)
    ax.invert_yaxis()  # Top result at the top
    ax.set_xlabel('Similarity Score', fontsize=12, fontweight='bold')
    ax.set_title(
        f'Top {top_k} Results for: "{query}"',
        fontsize=14,
        fontweight='bold',
        pad=20
    )
    ax.set_xlim(0, max(scores) * 1.15)

    plt.tight_layout()
    plt.show()


def plot_recommendation_scores(
    recommendations: List[ScoredPoint],
    top_k: int = 10,
    title_field: str = 'title'
) -> None:
    """
    Visualize recommendation scores.

    Args:
        recommendations: List of recommended points from Qdrant
        top_k: Number of recommendations to display
        title_field: Field name containing the title
    """
    # Extract data
    titles = []
    scores = []

    for i, rec in enumerate(recommendations[:top_k]):
        payload = rec.payload
        title = payload.get(title_field, f'Recommendation {i+1}')
        titles.append(title if len(title) < 50 else title[:47] + '...')
        scores.append(rec.score)

    # Create bar chart
    fig, ax = plt.subplots(figsize=(12, max(6, len(titles) * 0.6)))

    x_pos = np.arange(len(titles))
    bars = ax.bar(x_pos, scores, color='#45B7D1', edgecolor='black', linewidth=1)

    # Add score labels
    for bar, score in zip(bars, scores):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.,
            height + 0.01,
            f'{score:.3f}',
            ha='center',
            va='bottom',
            fontsize=9,
            fontweight='bold'
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(titles, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Recommendation Score', fontsize=12, fontweight='bold')
    ax.set_title(
        f'Top {top_k} Recommendations',
        fontsize=14,
        fontweight='bold',
        pad=20
    )

    plt.tight_layout()
    plt.show()


def plot_category_distribution(
    df: pd.DataFrame,
    category_column: str = 'category',
    title: str = 'Category Distribution'
) -> None:
    """
    Plot distribution of categories in the dataset.

    Args:
        df: DataFrame containing the data
        category_column: Name of the category column
        title: Title for the plot
    """
    # Count categories
    category_counts = df[category_column].value_counts()

    # Create pie chart and bar chart side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Pie chart
    colors = plt.cm.Set3(np.linspace(0, 1, len(category_counts)))
    ax1.pie(
        category_counts.values,
        labels=category_counts.index,
        autopct='%1.1f%%',
        colors=colors,
        startangle=90
    )
    ax1.set_title('Category Proportions', fontsize=12, fontweight='bold')

    # Bar chart
    bars = ax2.bar(
        range(len(category_counts)),
        category_counts.values,
        color=colors,
        edgecolor='black',
        linewidth=1
    )
    ax2.set_xticks(range(len(category_counts)))
    ax2.set_xticklabels(category_counts.index, rotation=45, ha='right')
    ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax2.set_title('Category Counts', fontsize=12, fontweight='bold')

    # Add count labels on bars
    for bar, count in zip(bars, category_counts.values):
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.,
            height,
            f'{int(count)}',
            ha='center',
            va='bottom',
            fontsize=10,
            fontweight='bold'
        )

    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()


def plot_embedding_distribution(
    embeddings: np.ndarray,
    sample_size: int = 1000,
    title: str = 'Embedding Norm Distribution'
) -> None:
    """
    Plot distribution of embedding norms.

    Args:
        embeddings: Array of embeddings (n_samples, n_features)
        sample_size: Number of samples to use for plotting
        title: Title for the plot
    """
    # Sample if too many embeddings
    if len(embeddings) > sample_size:
        indices = np.random.choice(len(embeddings), sample_size, replace=False)
        embeddings_sample = embeddings[indices]
    else:
        embeddings_sample = embeddings

    # Calculate norms
    norms = np.linalg.norm(embeddings_sample, axis=1)

    # Create histogram
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(norms, bins=50, color='#4ECDC4', edgecolor='black', alpha=0.7)
    ax.axvline(
        norms.mean(),
        color='red',
        linestyle='--',
        linewidth=2,
        label=f'Mean: {norms.mean():.3f}'
    )

    ax.set_xlabel('L2 Norm', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_performance_comparison(
    methods: List[str],
    latencies: List[float],
    throughputs: Optional[List[float]] = None
) -> None:
    """
    Compare performance metrics across different methods.

    Args:
        methods: List of method names
        latencies: List of latency values (ms)
        throughputs: Optional list of throughput values (queries/sec)
    """
    if throughputs:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    else:
        fig, ax1 = plt.subplots(figsize=(10, 6))

    # Latency plot
    bars1 = ax1.bar(range(len(methods)), latencies, color='#FF6B6B', edgecolor='black', linewidth=1)
    ax1.set_xticks(range(len(methods)))
    ax1.set_xticklabels(methods, rotation=45, ha='right')
    ax1.set_ylabel('Latency (ms)', fontsize=12, fontweight='bold')
    ax1.set_title('Search Latency Comparison', fontsize=12, fontweight='bold')

    # Add value labels
    for bar, latency in zip(bars1, latencies):
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.,
            height,
            f'{latency:.2f}',
            ha='center',
            va='bottom',
            fontsize=10,
            fontweight='bold'
        )

    # Throughput plot (if provided)
    if throughputs:
        bars2 = ax2.bar(range(len(methods)), throughputs, color='#4ECDC4', edgecolor='black', linewidth=1)
        ax2.set_xticks(range(len(methods)))
        ax2.set_xticklabels(methods, rotation=45, ha='right')
        ax2.set_ylabel('Throughput (queries/sec)', fontsize=12, fontweight='bold')
        ax2.set_title('Search Throughput Comparison', fontsize=12, fontweight='bold')

        # Add value labels
        for bar, throughput in zip(bars2, throughputs):
            height = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.,
                height,
                f'{throughput:.1f}',
                ha='center',
                va='bottom',
                fontsize=10,
                fontweight='bold'
            )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Example usage
    print("Visualization utilities loaded successfully!")
    print("\nAvailable functions:")
    print("- plot_memory_comparison()")
    print("- plot_search_results()")
    print("- plot_recommendation_scores()")
    print("- plot_category_distribution()")
    print("- plot_embedding_distribution()")
    print("- plot_performance_comparison()")
