"""
Generate Thesis Figures - Updated for Final Paper

This script generates publication-quality figures for the M.Sc. thesis,
using the actual experimental data from CSV files.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set publication-quality defaults
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9

# Color scheme
COLOR_PRIMARY = '#2E86AB'
COLOR_TOP5 = '#2E7D32'  # Changed to green for top 5
COLOR_REGRESSION = '#6A4C93'
COLOR_TOP5_REG = '#2E7D32'  # Changed to green for top 5

# Standard method name mapping for proper capitalization
# User preference: Lasso (not LASSO), Anova (not ANOVA), Select Percentile (not SelectPercentile)
METHOD_NAME_MAP = {
    'lasso_strict': 'Lasso Strict',
    'lasso_moderate': 'Lasso Moderate',
    'lasso_lenient': 'Lasso Lenient',
    'lasso_aggressive': 'Lasso Aggressive',
    'lasso_conservative': 'Lasso Conservative',
    'anova_small': 'Anova Small',
    'anova_medium': 'Anova Medium',
    'anova_large': 'Anova Large',
    'pca_small': 'PCA Small',
    'pca_medium': 'PCA Medium',
    'pca_95_variance': 'PCA 95% Var',
    'rfe_small': 'RFE Small',
    'rfe_medium': 'RFE Medium',
    'nmf_50': 'NMF 50',
    'chi_square_small': 'Chi-Square Small',
    'chi_square_medium': 'Chi-Square Medium',
    'mutual_info_small': 'Mutual Info Small',
    'mutual_info_medium': 'Mutual Info Medium',
    'information_gain_small': 'Info Gain Small',
    'information_gain_medium': 'Info Gain Medium',
    'random_forest_small': 'Random Forest Small',
    'random_forest_medium': 'Random Forest Medium',
    'random_forest_shallow': 'Random Forest Shallow',
    'relieff_small': 'ReliefF Small',
    'relieff_medium': 'ReliefF Medium',
    'variance_threshold': 'Variance Threshold',
    'drop_missing': 'Drop Missing',
    'drop_correlation': 'Drop Correlation',
    'select_percentile_10': 'Select Percentile 10',
    'select_percentile_25': 'Select Percentile 25',
    'select_percentile_50': 'Select Percentile 50',
    'select_from_model': 'Select From Model',
}


def standardize_method_name(name):
    """Convert method name to standardized capitalization."""
    return METHOD_NAME_MAP.get(name, name.replace('_', ' ').title())


def load_data():
    """Load clean CSV data."""
    base_path = Path('experiments/scanb_analysis')
    
    classification = pd.read_csv(base_path / 'individual_classification_clean.csv')
    regression = pd.read_csv(base_path / 'individual_regression_clean.csv')
    
    # Convert scores to numeric
    classification['cv_mean_score'] = pd.to_numeric(classification['cv_mean_score'], errors='coerce')
    regression['cv_mean_score'] = pd.to_numeric(regression['cv_mean_score'], errors='coerce')
    
    return classification, regression


def plot_accuracy_comparison_classification(df, output_path):
    """
    Generate classification accuracy comparison figure.
    
    Args:
        df: Classification results DataFrame
        output_path: Path to save the figure
    """
    # Sort by accuracy descending
    df_sorted = df.dropna(subset=['cv_mean_score']).sort_values('cv_mean_score', ascending=True)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create colors - top 5 highlighted
    n_methods = len(df_sorted)
    colors = [COLOR_PRIMARY] * n_methods
    for i in range(min(5, n_methods)):
        colors[n_methods - 1 - i] = COLOR_TOP5  # Top 5 are at the end (ascending sort)
    
    # Create horizontal bar chart
    y_pos = np.arange(len(df_sorted))
    bars = ax.barh(y_pos, df_sorted['cv_mean_score'] * 100, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    
    # Customize - use standardized method names
    ax.set_yticks(y_pos)
    ax.set_yticklabels([standardize_method_name(m) for m in df_sorted['method_name']], fontsize=9)
    ax.set_xlabel('Accuracy (%)', fontsize=11)
    ax.set_title('SCANB Classification: Method Performance (PAM50)', fontsize=12, fontweight='bold')
    
    # Add value labels
    for i, (bar, score) in enumerate(zip(bars, df_sorted['cv_mean_score'])):
        width = bar.get_width()
        ax.text(width + 0.3, bar.get_y() + bar.get_height()/2, 
                f'{score*100:.1f}%', va='center', fontsize=8)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLOR_TOP5, edgecolor='black', label='Top 5 (Green)'),
        Patch(facecolor=COLOR_PRIMARY, edgecolor='black', label='Other methods')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)
    
    # Add mean line
    mean_acc = df_sorted['cv_mean_score'].mean() * 100
    ax.axvline(mean_acc, color='red', linestyle='--', linewidth=1, alpha=0.7, label=f'Mean: {mean_acc:.1f}%')
    
    ax.set_xlim(0, 100)
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Saved: {output_path}")


def plot_accuracy_comparison_regression(df, output_path):
    """
    Generate regression R² comparison figure.
    
    Args:
        df: Regression results DataFrame
        output_path: Path to save the figure
    """
    # Sort by R² descending
    df_sorted = df.dropna(subset=['cv_mean_score']).sort_values('cv_mean_score', ascending=True)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create colors - top 5 highlighted
    n_methods = len(df_sorted)
    colors = [COLOR_REGRESSION] * n_methods
    for i in range(min(5, n_methods)):
        colors[n_methods - 1 - i] = COLOR_TOP5_REG  # Top 5 are at the end (ascending sort)
    
    # Create horizontal bar chart
    y_pos = np.arange(len(df_sorted))
    bars = ax.barh(y_pos, df_sorted['cv_mean_score'] * 100, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    
    # Customize - use standardized method names
    ax.set_yticks(y_pos)
    ax.set_yticklabels([standardize_method_name(m) for m in df_sorted['method_name']], fontsize=9)
    ax.set_xlabel('R² Score (%)', fontsize=11)
    ax.set_title('SCANB Regression: Method Performance (Lymphocyte Infiltration)', fontsize=12, fontweight='bold')
    
    # Add value labels
    for i, (bar, score) in enumerate(zip(bars, df_sorted['cv_mean_score'])):
        width = bar.get_width()
        ax.text(width + 0.2, bar.get_y() + bar.get_height()/2, 
                f'{score*100:.2f}%', va='center', fontsize=8)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLOR_TOP5_REG, edgecolor='black', label='Top 5 (Green)'),
        Patch(facecolor=COLOR_REGRESSION, edgecolor='black', label='Other methods')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)
    
    # Add mean line
    mean_r2 = df_sorted['cv_mean_score'].mean() * 100
    ax.axvline(mean_r2, color='red', linestyle='--', linewidth=1, alpha=0.7)
    
    ax.set_xlim(90, 100)  # Zoom in since all values are high
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Saved: {output_path}")


def find_pareto_optimal(df, score_col='cv_mean_score', time_col='fit_time'):
    """
    Find Pareto-optimal points (maximize score, minimize time).
    
    Args:
        df: DataFrame with score and time columns
        score_col: Column name for score to maximize
        time_col: Column name for time to minimize
        
    Returns:
        Boolean mask of Pareto-optimal points
    """
    scores = df[score_col].values
    times = df[time_col].values
    
    n = len(df)
    is_pareto = np.ones(n, dtype=bool)
    
    for i in range(n):
        for j in range(n):
            if i != j:
                # j dominates i if: j has better or equal score AND better or equal time
                # with at least one strictly better
                if (scores[j] >= scores[i] and times[j] <= times[i] and 
                    (scores[j] > scores[i] or times[j] < times[i])):
                    is_pareto[i] = False
                    break
    
    return is_pareto


def plot_pareto_classification(df, output_path):
    """
    Generate Pareto front figure for classification.
    
    Args:
        df: Classification results DataFrame
        output_path: Path to save the figure
    """
    df_clean = df.dropna(subset=['cv_mean_score', 'fit_time']).copy()
    df_clean['fit_time'] = pd.to_numeric(df_clean['fit_time'], errors='coerce')
    df_clean = df_clean.dropna(subset=['fit_time'])
    
    # Find Pareto-optimal points
    is_pareto = find_pareto_optimal(df_clean)
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Plot non-Pareto points
    non_pareto = df_clean[~is_pareto]
    ax.scatter(non_pareto['fit_time'], non_pareto['cv_mean_score'] * 100,
               s=80, c=COLOR_PRIMARY, alpha=0.6, edgecolor='white', linewidth=0.5,
               label='Other methods')
    
    # Plot Pareto-optimal points
    pareto = df_clean[is_pareto]
    ax.scatter(pareto['fit_time'], pareto['cv_mean_score'] * 100,
               s=180, c=COLOR_TOP5, alpha=0.9, edgecolor='black', linewidth=1.5,
               marker='*', label='Pareto-optimal')
    
    # Draw Pareto front line
    pareto_sorted = pareto.sort_values('fit_time')
    ax.plot(pareto_sorted['fit_time'], pareto_sorted['cv_mean_score'] * 100,
            'r--', alpha=0.5, linewidth=1.5)
    
    # Annotate Pareto-optimal points with adjusted positions to avoid overlap
    label_offsets = {
        'select_percentile_10': (10, 10),
        'select_percentile_25': (10, -15),
        'lasso_moderate': (10, 5),
        'lasso_strict': (10, -10),
        'anova_small': (10, 10),
        'anova_medium': (10, -10),
        'anova_large': (10, 5),
    }
    for _, row in pareto.iterrows():
        offset = label_offsets.get(row['method_name'], (10, 5))
        ax.annotate(standardize_method_name(row['method_name']), 
                   (row['fit_time'], row['cv_mean_score'] * 100),
                   xytext=offset, textcoords='offset points',
                   fontsize=8, fontweight='bold', color=COLOR_TOP5,
                   arrowprops=dict(arrowstyle='-', color='gray', alpha=0.5) if abs(offset[0]) > 15 or abs(offset[1]) > 15 else None)
    
    ax.set_xlabel('Execution Time (seconds)', fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title('SCANB Classification: Accuracy vs. Speed Trade-off', fontsize=12, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Saved: {output_path}")


def plot_pareto_regression(df, output_path):
    """
    Generate Pareto front figure for regression.
    
    Args:
        df: Regression results DataFrame
        output_path: Path to save the figure
    """
    df_clean = df.dropna(subset=['cv_mean_score', 'fit_time']).copy()
    df_clean['fit_time'] = pd.to_numeric(df_clean['fit_time'], errors='coerce')
    df_clean = df_clean.dropna(subset=['fit_time'])
    
    # Find Pareto-optimal points
    is_pareto = find_pareto_optimal(df_clean)
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Plot non-Pareto points
    non_pareto = df_clean[~is_pareto]
    ax.scatter(non_pareto['fit_time'], non_pareto['cv_mean_score'] * 100,
               s=80, c=COLOR_REGRESSION, alpha=0.6, edgecolor='white', linewidth=0.5,
               label='Other methods')
    
    # Plot Pareto-optimal points
    pareto = df_clean[is_pareto]
    ax.scatter(pareto['fit_time'], pareto['cv_mean_score'] * 100,
               s=180, c=COLOR_TOP5_REG, alpha=0.9, edgecolor='black', linewidth=1.5,
               marker='*', label='Pareto-optimal')
    
    # Draw Pareto front line
    pareto_sorted = pareto.sort_values('fit_time')
    ax.plot(pareto_sorted['fit_time'], pareto_sorted['cv_mean_score'] * 100,
            color=COLOR_TOP5_REG, linestyle='--', alpha=0.5, linewidth=1.5)
    
    # Annotate Pareto-optimal points with adjusted positions
    label_offsets = {
        'select_percentile_10': (10, -15),
        'select_percentile_25': (10, 10),
        'lasso_moderate': (10, -10),
        'anova_small': (10, 10),
        'anova_medium': (10, -10),
        'anova_large': (10, 5),
    }
    for _, row in pareto.iterrows():
        offset = label_offsets.get(row['method_name'], (10, 5))
        ax.annotate(standardize_method_name(row['method_name']), 
                   (row['fit_time'], row['cv_mean_score'] * 100),
                   xytext=offset, textcoords='offset points',
                   fontsize=8, fontweight='bold', color=COLOR_TOP5_REG,
                   arrowprops=dict(arrowstyle='-', color='gray', alpha=0.5) if abs(offset[0]) > 15 or abs(offset[1]) > 15 else None)
    
    ax.set_xlabel('Execution Time (seconds)', fontsize=11)
    ax.set_ylabel('R² Score (%)', fontsize=11)
    ax.set_title('SCANB Regression: R² vs. Speed Trade-off', fontsize=12, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Zoom to relevant range
    ax.set_ylim(93, 100.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Saved: {output_path}")


def plot_ranking_comparison(scanb_df, output_path):
    """
    Generate cross-domain ranking comparison figure.
    
    Shows method rankings on SCANB vs 20 Newsgroups with color coding
    for stability (green = stable, red = unstable).
    
    Rank 1 = Best (highest accuracy), higher rank = worse.
    Average rank = (SCANB rank + 20 Newsgroups rank) / 2
    
    Args:
        scanb_df: SCANB classification results DataFrame
        output_path: Path to save the figure
    """
    # Load 20 Newsgroups results
    newsgroups_path = Path('experiments/external_results/20 Newsgroups/external_validation_results.csv')
    newsgroups_df = pd.read_csv(newsgroups_path)
    newsgroups_df['cv_mean_score'] = pd.to_numeric(newsgroups_df['cv_mean_score'], errors='coerce')
    
    # Get common methods (successful in both datasets)
    scanb_clean = scanb_df.dropna(subset=['cv_mean_score']).copy()
    newsgroups_clean = newsgroups_df.dropna(subset=['cv_mean_score']).copy()
    
    common_methods = set(scanb_clean['method_name']) & set(newsgroups_clean['method_name'])
    
    # Create ranking DataFrames (rank 1 = highest accuracy = best)
    scanb_ranked = scanb_clean[scanb_clean['method_name'].isin(common_methods)].copy()
    scanb_ranked['scanb_rank'] = scanb_ranked['cv_mean_score'].rank(ascending=False)
    
    newsgroups_ranked = newsgroups_clean[newsgroups_clean['method_name'].isin(common_methods)].copy()
    newsgroups_ranked['newsgroups_rank'] = newsgroups_ranked['cv_mean_score'].rank(ascending=False)
    
    # Merge
    merged = scanb_ranked[['method_name', 'scanb_rank', 'cv_mean_score']].merge(
        newsgroups_ranked[['method_name', 'newsgroups_rank', 'cv_mean_score']],
        on='method_name',
        suffixes=('_scanb', '_newsgroups')
    )
    
    # Calculate rank difference and average rank
    merged['rank_diff'] = abs(merged['scanb_rank'] - merged['newsgroups_rank'])
    merged['avg_rank'] = (merged['scanb_rank'] + merged['newsgroups_rank']) / 2
    
    # Sort by average rank DESCENDING so best (rank 1) appears at TOP
    # In barh, the first item is at bottom, so we sort descending to get best at top
    merged = merged.sort_values('avg_rank', ascending=False)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    y_pos = np.arange(len(merged))
    bar_height = 0.35
    
    # Color based on stability (rank difference)
    # Stable: < 3, Moderate: 3-4, Unstable: > 4
    colors_scanb = []
    colors_news = []
    for _, row in merged.iterrows():
        if row['rank_diff'] < 3:
            colors_scanb.append('#2E7D32')  # Dark green - stable
            colors_news.append('#4CAF50')   # Light green
        elif row['rank_diff'] <= 4:
            colors_scanb.append('#FF8F00')  # Orange - moderate
            colors_news.append('#FFB74D')   # Light orange
        else:
            colors_scanb.append('#C62828')  # Dark red - unstable
            colors_news.append('#EF5350')   # Light red
    
    # Plot bars
    bars1 = ax.barh(y_pos - bar_height/2, merged['scanb_rank'], bar_height,
                    color=colors_scanb, alpha=0.9, edgecolor='black', linewidth=0.5,
                    label='SCANB (Genomics)')
    bars2 = ax.barh(y_pos + bar_height/2, merged['newsgroups_rank'], bar_height,
                    color=colors_news, alpha=0.9, edgecolor='black', linewidth=0.5,
                    label='20 Newsgroups (Text)')
    
    # Customize - use standardized method names
    ax.set_yticks(y_pos)
    ax.set_yticklabels([standardize_method_name(m) for m in merged['method_name']], fontsize=10)
    ax.set_xlabel('Rank (1 = Best Accuracy)', fontsize=11)
    ax.set_title('Cross-Domain Ranking Comparison: SCANB vs. 20 Newsgroups\n(Best methods at top, sorted by average rank)', 
                 fontsize=12, fontweight='bold')
    ax.invert_xaxis()  # Lower rank (better) on the right side
    ax.grid(axis='x', alpha=0.3)
    
    # Add rank difference annotations on the right side (black color)
    for i, (_, row) in enumerate(merged.iterrows()):
        diff = int(row['rank_diff'])
        ax.annotate(f'Δ{diff}', xy=(0.3, y_pos[i]), fontsize=9, fontweight='bold',
                   color='black', ha='center', va='center')
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2E7D32', edgecolor='black', label='Stable (Δ < 3)'),
        Patch(facecolor='#FF8F00', edgecolor='black', label='Moderate (Δ 3-4)'),
        Patch(facecolor='#C62828', edgecolor='black', label='Unstable (Δ > 4)'),
    ]
    ax.legend(handles=legend_elements, loc='lower left', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Saved: {output_path}")


def plot_accuracy_correlation(scanb_df, output_path):
    """
    Generate improved cross-domain accuracy correlation figure.
    
    Shows SCANB accuracy vs 20 Newsgroups accuracy with:
    - Larger dots
    - Readable labels
    - Top 5 methods emphasized
    
    Args:
        scanb_df: SCANB classification results DataFrame
        output_path: Path to save the figure
    """
    # Load 20 Newsgroups results
    newsgroups_path = Path('experiments/external_results/20 Newsgroups/external_validation_results.csv')
    newsgroups_df = pd.read_csv(newsgroups_path)
    newsgroups_df['cv_mean_score'] = pd.to_numeric(newsgroups_df['cv_mean_score'], errors='coerce')
    
    # Get common methods
    scanb_clean = scanb_df.dropna(subset=['cv_mean_score']).copy()
    newsgroups_clean = newsgroups_df.dropna(subset=['cv_mean_score']).copy()
    common = set(scanb_clean['method_name']) & set(newsgroups_clean['method_name'])
    
    # Merge data
    scanb_subset = scanb_clean[scanb_clean['method_name'].isin(common)][['method_name', 'cv_mean_score']].copy()
    scanb_subset.columns = ['method_name', 'scanb_acc']
    
    newsgroups_subset = newsgroups_clean[newsgroups_clean['method_name'].isin(common)][['method_name', 'cv_mean_score']].copy()
    newsgroups_subset.columns = ['method_name', 'news_acc']
    
    merged = scanb_subset.merge(newsgroups_subset, on='method_name')
    merged['scanb_acc'] *= 100
    merged['news_acc'] *= 100
    
    # Calculate average accuracy to find top 5
    merged['avg_acc'] = (merged['scanb_acc'] + merged['news_acc']) / 2
    merged = merged.sort_values('avg_acc', ascending=False)
    top5 = merged.head(5)['method_name'].tolist()
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot non-top-5 methods
    other = merged[~merged['method_name'].isin(top5)]
    ax.scatter(other['scanb_acc'], other['news_acc'], 
               s=150, c=COLOR_PRIMARY, alpha=0.7, edgecolor='black', linewidth=1,
               label='Other methods')
    
    # Plot top 5 methods with emphasis
    top5_data = merged[merged['method_name'].isin(top5)]
    ax.scatter(top5_data['scanb_acc'], top5_data['news_acc'],
               s=250, c=COLOR_TOP5, alpha=0.9, edgecolor='black', linewidth=2,
               marker='*', label='Top 5 (by avg accuracy)')
    
    # Add labels with smart positioning to avoid overlap
    # Carefully tuned offsets based on actual coordinates:
    # - lasso_strict (89.6, 73.0), lasso_moderate (89.7, 72.9), drop_missing (88.8, 73.0) - cluster!
    # - info_gain (88.1, 37.7), mutual_info (88.1, 37.7) - IDENTICAL!
    label_offsets = {
        # Top-right cluster (high accuracy both)
        'lasso_strict': (10, 15),
        'lasso_moderate': (10, -10),
        'drop_missing': (-70, 5),
        'select_percentile_25': (10, -15),
        'select_percentile_10': (10, 10),
        # Middle cluster
        'pca_95_variance': (10, -15),
        'pca_medium': (10, 10),
        # Bottom-middle cluster (identical coords!)
        'mutual_info_medium': (-80, 15),
        'information_gain_medium': (10, -15),
        # Random forest alone
        'random_forest_medium': (10, 10),
        # ANOVA cluster
        'anova_large': (10, 10),
        'anova_medium': (10, -15),
        'anova_small': (10, 5),
        # Chi-square
        'chi_square_medium': (10, 10),
    }
    
    for _, row in merged.iterrows():
        is_top5 = row['method_name'] in top5
        fontweight = 'bold' if is_top5 else 'normal'
        fontsize = 8
        color = COLOR_TOP5 if is_top5 else 'black'
        
        # Get custom offset or default
        offset = label_offsets.get(row['method_name'], (10, 5))
        
        # Use standardized method name
        short_name = standardize_method_name(row['method_name'])
        
        # Determine alignment based on offset direction
        ha = 'left' if offset[0] > 0 else 'right'
        
        ax.annotate(short_name, 
                   (row['scanb_acc'], row['news_acc']),
                   xytext=offset, textcoords='offset points',
                   fontsize=fontsize, fontweight=fontweight, color=color,
                   ha=ha, va='center',
                   arrowprops=dict(arrowstyle='-', color='gray', alpha=0.5, lw=0.5) if abs(offset[0]) > 50 else None)
    
    # Add correlation line
    from scipy import stats
    slope, intercept, r_value, p_value, std_err = stats.linregress(merged['scanb_acc'], merged['news_acc'])
    x_line = np.linspace(merged['scanb_acc'].min(), merged['scanb_acc'].max(), 100)
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, 'r--', linewidth=2, alpha=0.7, 
            label=f'Correlation: ρ = {r_value:.3f}')
    
    # Customize
    ax.set_xlabel('SCANB Classification Accuracy (%)', fontsize=12)
    ax.set_ylabel('20 Newsgroups Classification Accuracy (%)', fontsize=12)
    ax.set_title('Cross-Domain Accuracy Correlation\n(Genomics vs. Text Classification)', 
                 fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Set axis limits with padding
    ax.set_xlim(merged['scanb_acc'].min() - 3, merged['scanb_acc'].max() + 3)
    ax.set_ylim(merged['news_acc'].min() - 5, merged['news_acc'].max() + 5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Saved: {output_path}")


def plot_performance_heatmap(scanb_df, output_path):
    """
    Generate improved performance heatmap showing accuracy across domains.
    
    Args:
        scanb_df: SCANB classification results DataFrame
        output_path: Path to save the figure
    """
    # Load 20 Newsgroups results
    newsgroups_path = Path('experiments/external_results/20 Newsgroups/external_validation_results.csv')
    newsgroups_df = pd.read_csv(newsgroups_path)
    newsgroups_df['cv_mean_score'] = pd.to_numeric(newsgroups_df['cv_mean_score'], errors='coerce')
    
    # Get common methods
    scanb_clean = scanb_df.dropna(subset=['cv_mean_score']).copy()
    newsgroups_clean = newsgroups_df.dropna(subset=['cv_mean_score']).copy()
    common = set(scanb_clean['method_name']) & set(newsgroups_clean['method_name'])
    
    # Create data for heatmap
    methods = sorted(common)
    scanb_acc = []
    news_acc = []
    
    for method in methods:
        s = scanb_clean[scanb_clean['method_name'] == method]['cv_mean_score'].values[0] * 100
        n = newsgroups_clean[newsgroups_clean['method_name'] == method]['cv_mean_score'].values[0] * 100
        scanb_acc.append(s)
        news_acc.append(n)
    
    # Create DataFrame for heatmap
    data = pd.DataFrame({
        'Method': methods,
        'Genomics (SCANB)': scanb_acc,
        'Text (20 News)': news_acc
    })
    
    # Sort by average accuracy
    data['avg'] = (data['Genomics (SCANB)'] + data['Text (20 News)']) / 2
    data = data.sort_values('avg', ascending=False)
    data = data.drop('avg', axis=1)
    
    # Use standardized method names
    data['Method'] = data['Method'].apply(standardize_method_name)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Prepare data for heatmap
    heatmap_data = data.set_index('Method')[['Genomics (SCANB)', 'Text (20 News)']].T
    
    # Create heatmap
    im = ax.imshow(heatmap_data.values, cmap='RdYlGn', aspect='auto', vmin=20, vmax=100)
    
    # Set ticks
    ax.set_xticks(np.arange(len(heatmap_data.columns)))
    ax.set_yticks(np.arange(len(heatmap_data.index)))
    ax.set_xticklabels(heatmap_data.columns, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(heatmap_data.index, fontsize=11)
    
    # Add grid lines to separate rows
    ax.set_xticks(np.arange(-0.5, len(heatmap_data.columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(heatmap_data.index), 1), minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=2)
    
    # Add thicker line between the two rows
    ax.axhline(y=0.5, color='black', linewidth=3)
    
    # Add value annotations
    for i in range(len(heatmap_data.index)):
        for j in range(len(heatmap_data.columns)):
            val = heatmap_data.values[i, j]
            color = 'white' if val < 50 else 'black'
            ax.text(j, i, f'{val:.1f}%', ha='center', va='center', 
                   fontsize=9, fontweight='bold', color=color)
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.5)
    cbar.set_label('Accuracy (%)', fontsize=11)
    
    # Title
    ax.set_title('Cross-Domain Performance Heatmap\n(Green = High Accuracy, Red = Low Accuracy)', 
                 fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Saved: {output_path}")


def plot_combination_analysis(output_path):
    """
    Generate improved combination analysis figure with readable text.
    
    Args:
        output_path: Path to save the figure
    """
    base_path = Path('experiments/scanb_analysis')
    
    combo_cat = pd.read_csv(base_path / 'combinations_categorical_clean.csv')
    combo_cont = pd.read_csv(base_path / 'combinations_continuous_clean.csv')
    
    # Create figure with larger size for readability
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Shorten long names for readability
    def shorten_name(name):
        replacements = {
            'Full Preprocessing + Statistical': 'Full Preproc + Stat',
            'Comprehensive Pipeline': 'Comprehensive',
            'Statistical Only - ANOVA': 'Stat: Anova',
            'Statistical Only - Mutual Info': 'Stat: Mutual Info',
            'Model-Based Only - LASSO': 'Model: Lasso',
            'Model-Based Only - RF': 'Model: RF',
            'Preprocessing Only': 'Preprocessing',
            'Statistical + Model-Based': 'Stat + Model',
            'Multi-Statistical': 'Multi-Stat',
            'Multi-Model-Based': 'Multi-Model',
            'Four-Stage Pipeline': 'Four-Stage',
            'Percentile + Model': 'Percentile + Model',
            'Information Gain Pipeline': 'Info Gain',
            'ReliefF Pipeline': 'ReliefF',
            'Correlation + ANOVA': 'Corr + Anova',
            'Correlation + RF': 'Corr + RF',
            'New Statistical Methods': 'New Stat',
            'High Reduction': 'High Reduction',
            'Conservative': 'Conservative',
            'PCA-Based': 'PCA-Based'
        }
        return replacements.get(name, name[:20])
    
    combo_cat['short_name'] = combo_cat['combination_name'].apply(shorten_name)
    combo_cont['short_name'] = combo_cont['combination_name'].apply(shorten_name)
    
    # Classification - Runtime (sorted: fastest at top = descending so fastest ends at top of barh)
    df_cat = combo_cat.copy().sort_values('total_time', ascending=False)
    bars1 = axes[0, 0].barh(range(len(df_cat)), df_cat['total_time'],
                           color=COLOR_PRIMARY, alpha=0.8, edgecolor='black', linewidth=0.5)
    axes[0, 0].set_yticks(range(len(df_cat)))
    axes[0, 0].set_yticklabels(df_cat['short_name'], fontsize=10)
    axes[0, 0].set_xlabel('Time (seconds)', fontsize=11)
    axes[0, 0].set_title('Classification Pipelines: Execution Time', fontsize=12, fontweight='bold')
    axes[0, 0].set_xscale('log')
    axes[0, 0].grid(axis='x', alpha=0.3)
    
    # Classification - Reduction (sorted)
    df_cat_red = combo_cat.copy().sort_values('reduction_ratio', ascending=False)
    bars2 = axes[0, 1].barh(range(len(df_cat_red)), df_cat_red['reduction_ratio'] * 100,
                           color=COLOR_TOP5, alpha=0.8, edgecolor='black', linewidth=0.5)
    axes[0, 1].set_yticks(range(len(df_cat_red)))
    axes[0, 1].set_yticklabels(df_cat_red['short_name'], fontsize=10)
    axes[0, 1].set_xlabel('Feature Reduction (%)', fontsize=11)
    axes[0, 1].set_title('Classification Pipelines: Feature Reduction', fontsize=12, fontweight='bold')
    axes[0, 1].grid(axis='x', alpha=0.3)
    
    # Regression - Runtime (sorted: fastest at top)
    df_cont = combo_cont.copy().sort_values('total_time', ascending=False)
    bars3 = axes[1, 0].barh(range(len(df_cont)), df_cont['total_time'],
                           color=COLOR_REGRESSION, alpha=0.8, edgecolor='black', linewidth=0.5)
    axes[1, 0].set_yticks(range(len(df_cont)))
    axes[1, 0].set_yticklabels(df_cont['short_name'], fontsize=10)
    axes[1, 0].set_xlabel('Time (seconds)', fontsize=11)
    axes[1, 0].set_title('Regression Pipelines: Execution Time', fontsize=12, fontweight='bold')
    axes[1, 0].set_xscale('log')
    axes[1, 0].grid(axis='x', alpha=0.3)
    
    # Regression - Reduction (sorted)
    df_cont_red = combo_cont.copy().sort_values('reduction_ratio', ascending=False)
    bars4 = axes[1, 1].barh(range(len(df_cont_red)), df_cont_red['reduction_ratio'] * 100,
                           color=COLOR_TOP5_REG, alpha=0.8, edgecolor='black', linewidth=0.5)
    axes[1, 1].set_yticks(range(len(df_cont_red)))
    axes[1, 1].set_yticklabels(df_cont_red['short_name'], fontsize=10)
    axes[1, 1].set_xlabel('Feature Reduction (%)', fontsize=11)
    axes[1, 1].set_title('Regression Pipelines: Feature Reduction', fontsize=12, fontweight='bold')
    axes[1, 1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Saved: {output_path}")


def plot_speed_comparison_classification(df, output_path):
    """
    Generate classification speed comparison figure.
    
    Shows execution time for all methods, sorted fastest to slowest,
    with top 5 fastest methods highlighted.
    
    Args:
        df: DataFrame with classification results (must have 'method_name', 'fit_time')
        output_path: Path to save the figure
    """
    # Sort by fit_time (ascending=False so fastest ends at top after barh)
    df_sorted = df.copy().sort_values('fit_time', ascending=False)
    
    # Identify top 5 fastest
    top5_methods = df.nsmallest(5, 'fit_time')['method_name'].tolist()
    
    # Create colors array
    colors = [COLOR_TOP5 if m in top5_methods else COLOR_PRIMARY 
              for m in df_sorted['method_name']]
    
    # Use standardized method names
    method_labels = [standardize_method_name(n) for n in df_sorted['method_name']]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 10))
    
    bars = ax.barh(range(len(df_sorted)), df_sorted['fit_time'],
                   color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax.set_yticks(range(len(df_sorted)))
    ax.set_yticklabels(method_labels, fontsize=9)
    ax.set_xlabel('Execution Time (seconds)', fontsize=11)
    ax.set_title('Classification Methods: Execution Time\n(Green = Top 5 Fastest)', 
                 fontsize=13, fontweight='bold')
    ax.set_xscale('log')
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Add time annotations for top 5
    for i, (idx, row) in enumerate(df_sorted.iterrows()):
        if row['method_name'] in top5_methods:
            time_val = row['fit_time']
            ax.annotate(f'{time_val:.2f}s', 
                       xy=(time_val, list(df_sorted['method_name']).index(row['method_name'])),
                       xytext=(5, 0), textcoords='offset points',
                       fontsize=8, fontweight='bold', color=COLOR_TOP5)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLOR_TOP5, edgecolor='black', label='Top 5 Fastest (Green)'),
        Patch(facecolor=COLOR_PRIMARY, edgecolor='black', label='Other Methods')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Saved: {output_path}")


def plot_speed_comparison_regression(df, output_path):
    """
    Generate regression speed comparison figure.
    
    Shows execution time for all methods, sorted fastest to slowest,
    with top 5 fastest methods highlighted.
    
    Args:
        df: DataFrame with regression results (must have 'method_name', 'fit_time')
        output_path: Path to save the figure
    """
    # Sort by fit_time (ascending=False so fastest ends at top after barh)
    df_sorted = df.copy().sort_values('fit_time', ascending=False)
    
    # Identify top 5 fastest
    top5_methods = df.nsmallest(5, 'fit_time')['method_name'].tolist()
    
    # Create colors array
    colors = [COLOR_TOP5_REG if m in top5_methods else COLOR_REGRESSION 
              for m in df_sorted['method_name']]
    
    # Use standardized method names
    method_labels = [standardize_method_name(n) for n in df_sorted['method_name']]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 10))
    
    bars = ax.barh(range(len(df_sorted)), df_sorted['fit_time'],
                   color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax.set_yticks(range(len(df_sorted)))
    ax.set_yticklabels(method_labels, fontsize=9)
    ax.set_xlabel('Execution Time (seconds)', fontsize=11)
    ax.set_title('Regression Methods: Execution Time\n(Green = Top 5 Fastest)', 
                 fontsize=13, fontweight='bold')
    ax.set_xscale('log')
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Add time annotations for top 5
    for i, (idx, row) in enumerate(df_sorted.iterrows()):
        if row['method_name'] in top5_methods:
            time_val = row['fit_time']
            ax.annotate(f'{time_val:.2f}s', 
                       xy=(time_val, list(df_sorted['method_name']).index(row['method_name'])),
                       xytext=(5, 0), textcoords='offset points',
                       fontsize=8, fontweight='bold', color=COLOR_TOP5_REG)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLOR_TOP5_REG, edgecolor='black', label='Top 5 Fastest (Green)'),
        Patch(facecolor=COLOR_REGRESSION, edgecolor='black', label='Other Methods')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ Saved: {output_path}")


def main():
    """Main function to generate all figures."""
    print("=" * 70)
    print("📊 GENERATING THESIS FIGURES")
    print("=" * 70)
    
    # Output directory
    output_dir = Path('mlds_final_project/images')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("\n📂 Loading data...")
    classification, regression = load_data()
    print(f"   Classification: {len(classification)} methods")
    print(f"   Regression: {len(regression)} methods")
    
    # Generate figures
    print("\n🎨 Generating figures...")
    
    # Issue 2: Separate accuracy comparison figures
    plot_accuracy_comparison_classification(
        classification, 
        output_dir / 'accuracy_comparison_classification.png'
    )
    
    plot_accuracy_comparison_regression(
        regression,
        output_dir / 'accuracy_comparison_regression.png'
    )
    
    # Issue 4: Separate Pareto front figures
    plot_pareto_classification(
        classification,
        output_dir / 'pareto_fronts_classification.png'
    )
    
    plot_pareto_regression(
        regression,
        output_dir / 'pareto_fronts_regression.png'
    )
    
    # Issue 5: Improved combination analysis
    plot_combination_analysis(
        output_dir / 'combination_analysis.png'
    )
    
    # Issue 7: Improved ranking comparison
    plot_ranking_comparison(
        classification,
        output_dir / 'ranking_comparison.png'
    )
    
    # Issue 8: Improved accuracy correlation
    plot_accuracy_correlation(
        classification,
        output_dir / 'accuracy_correlation.png'
    )
    
    # Issue 9: Improved performance heatmap
    plot_performance_heatmap(
        classification,
        output_dir / 'performance_heatmap.png'
    )
    
    # Issue 11: Separate speed comparison figures
    plot_speed_comparison_classification(
        classification,
        output_dir / 'speed_comparison_classification.png'
    )
    
    plot_speed_comparison_regression(
        regression,
        output_dir / 'speed_comparison_regression.png'
    )
    
    print("\n" + "=" * 70)
    print("✅ ALL FIGURES GENERATED")
    print("=" * 70)
    print(f"\n📁 Figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
