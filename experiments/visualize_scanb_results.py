"""
Visualization Script for SCANB Experiment Results

Generates publication-quality figures and plots for thesis:
- Performance comparisons (accuracy, R², speed)
- Feature reduction patterns
- Method category analysis
- Pareto fronts (accuracy vs speed, accuracy vs features)
- Heatmaps and correlation plots

All figures are saved in high resolution for thesis inclusion.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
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
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.titlesize'] = 13

# Color palette
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'tertiary': '#F18F01',
    'quaternary': '#C73E1D',
    'success': '#06A77D',
    'warning': '#F77F00',
    'preprocessing': '#4ECDC4',
    'statistical': '#FF6B6B',
    'model_based': '#95E1D3',
    'dimensionality': '#F38181',
}


class SCANBVisualizer:
    """Creates visualizations for SCANB experiment results."""
    
    def __init__(self, analysis_dir: str = "experiments/scanb_analysis"):
        """Initialize visualizer with analysis data."""
        self.analysis_dir = Path(analysis_dir)
        self.output_dir = self.analysis_dir / "figures"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load data
        self.classification = None
        self.regression = None
        self.combo_categorical = None
        self.combo_continuous = None
        
        self._load_data()
    
    def _load_data(self) -> None:
        """Load cleaned CSV data."""
        print("📂 Loading data for visualization...")
        
        files = {
            'classification': "individual_classification_clean.csv",
            'regression': "individual_regression_clean.csv",
            'combo_categorical': "combinations_categorical_clean.csv",
            'combo_continuous': "combinations_continuous_clean.csv",
        }
        
        for key, filename in files.items():
            filepath = self.analysis_dir / filename
            if filepath.exists():
                setattr(self, key, pd.read_csv(filepath))
                print(f"  ✅ Loaded {key}")
        
        print()
    
    def plot_accuracy_comparison(self) -> None:
        """Plot accuracy comparison across all methods."""
        if self.classification is None or self.regression is None:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Classification accuracy
        df_class = self.classification.copy()
        df_class['cv_mean_score'] = pd.to_numeric(df_class['cv_mean_score'], errors='coerce')
        df_class = df_class.dropna(subset=['cv_mean_score']).sort_values('cv_mean_score', ascending=False)
        
        ax1.barh(range(len(df_class)), df_class['cv_mean_score'], color=COLORS['primary'], alpha=0.7)
        ax1.set_yticks(range(len(df_class)))
        ax1.set_yticklabels(df_class['method_name'], fontsize=8)
        ax1.set_xlabel('Accuracy')
        ax1.set_title('Classification Methods (PAM50)')
        ax1.axvline(df_class['cv_mean_score'].mean(), color='red', linestyle='--', linewidth=1, label='Mean')
        ax1.legend()
        ax1.grid(axis='x', alpha=0.3)
        
        # Regression R²
        df_reg = self.regression.copy()
        df_reg['cv_mean_score'] = pd.to_numeric(df_reg['cv_mean_score'], errors='coerce')
        df_reg = df_reg.dropna(subset=['cv_mean_score']).sort_values('cv_mean_score', ascending=False)
        
        ax2.barh(range(len(df_reg)), df_reg['cv_mean_score'], color=COLORS['secondary'], alpha=0.7)
        ax2.set_yticks(range(len(df_reg)))
        ax2.set_yticklabels(df_reg['method_name'], fontsize=8)
        ax2.set_xlabel('R² Score')
        ax2.set_title('Regression Methods (Lympho)')
        ax2.axvline(df_reg['cv_mean_score'].mean(), color='red', linestyle='--', linewidth=1, label='Mean')
        ax2.legend()
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'accuracy_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Generated: accuracy_comparison.png")
    
    def plot_speed_comparison(self) -> None:
        """Plot speed comparison across methods."""
        if self.classification is None or self.regression is None:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Classification speed
        df_class = self.classification.copy().sort_values('fit_time')
        
        ax1.barh(range(len(df_class)), df_class['fit_time'], color=COLORS['tertiary'], alpha=0.7)
        ax1.set_yticks(range(len(df_class)))
        ax1.set_yticklabels(df_class['method_name'], fontsize=8)
        ax1.set_xlabel('Time (seconds)')
        ax1.set_title('Classification Methods - Speed')
        ax1.set_xscale('log')
        ax1.grid(axis='x', alpha=0.3)
        
        # Regression speed
        df_reg = self.regression.copy().sort_values('fit_time')
        
        ax2.barh(range(len(df_reg)), df_reg['fit_time'], color=COLORS['quaternary'], alpha=0.7)
        ax2.set_yticks(range(len(df_reg)))
        ax2.set_yticklabels(df_reg['method_name'], fontsize=8)
        ax2.set_xlabel('Time (seconds)')
        ax2.set_title('Regression Methods - Speed')
        ax2.set_xscale('log')
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'speed_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Generated: speed_comparison.png")
    
    def plot_pareto_fronts(self) -> None:
        """Plot Pareto fronts for accuracy vs speed trade-offs."""
        if self.classification is None or self.regression is None:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Classification Pareto front
        df_class = self.classification.copy()
        df_class['cv_mean_score'] = pd.to_numeric(df_class['cv_mean_score'], errors='coerce')
        df_class = df_class.dropna(subset=['cv_mean_score'])
        
        scatter = ax1.scatter(df_class['fit_time'], df_class['cv_mean_score'],
                             s=100, c=df_class['n_features_selected'], 
                             cmap='viridis', alpha=0.6, edgecolors='black', linewidth=0.5)
        
        # Annotate top performers
        top_acc = df_class.nlargest(3, 'cv_mean_score')
        for _, row in top_acc.iterrows():
            ax1.annotate(row['method_name'], 
                        (row['fit_time'], row['cv_mean_score']),
                        fontsize=7, ha='right', va='bottom',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))
        
        ax1.set_xlabel('Time (seconds)')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Classification: Accuracy vs Speed Trade-off')
        ax1.set_xscale('log')
        ax1.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax1, label='# Features Selected')
        
        # Regression Pareto front
        df_reg = self.regression.copy()
        df_reg['cv_mean_score'] = pd.to_numeric(df_reg['cv_mean_score'], errors='coerce')
        df_reg = df_reg.dropna(subset=['cv_mean_score'])
        
        scatter = ax2.scatter(df_reg['fit_time'], df_reg['cv_mean_score'],
                             s=100, c=df_reg['n_features_selected'],
                             cmap='plasma', alpha=0.6, edgecolors='black', linewidth=0.5)
        
        # Annotate top performers
        top_r2 = df_reg.nlargest(3, 'cv_mean_score')
        for _, row in top_r2.iterrows():
            ax2.annotate(row['method_name'],
                        (row['fit_time'], row['cv_mean_score']),
                        fontsize=7, ha='right', va='bottom',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))
        
        ax2.set_xlabel('Time (seconds)')
        ax2.set_ylabel('R² Score')
        ax2.set_title('Regression: R² vs Speed Trade-off')
        ax2.set_xscale('log')
        ax2.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax2, label='# Features Selected')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'pareto_fronts.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Generated: pareto_fronts.png")
    
    def plot_feature_reduction(self) -> None:
        """Plot feature reduction patterns."""
        if self.classification is None or self.regression is None:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Classification reduction ratios
        df_class = self.classification.copy().sort_values('reduction_ratio', ascending=False)
        axes[0, 0].barh(range(len(df_class)), df_class['reduction_ratio'] * 100,
                       color=COLORS['success'], alpha=0.7)
        axes[0, 0].set_yticks(range(len(df_class)))
        axes[0, 0].set_yticklabels(df_class['method_name'], fontsize=8)
        axes[0, 0].set_xlabel('Reduction %')
        axes[0, 0].set_title('Classification: Feature Reduction Ratios')
        axes[0, 0].grid(axis='x', alpha=0.3)
        
        # Regression reduction ratios
        df_reg = self.regression.copy().sort_values('reduction_ratio', ascending=False)
        axes[0, 1].barh(range(len(df_reg)), df_reg['reduction_ratio'] * 100,
                       color=COLORS['warning'], alpha=0.7)
        axes[0, 1].set_yticks(range(len(df_reg)))
        axes[0, 1].set_yticklabels(df_reg['method_name'], fontsize=8)
        axes[0, 1].set_xlabel('Reduction %')
        axes[0, 1].set_title('Regression: Feature Reduction Ratios')
        axes[0, 1].grid(axis='x', alpha=0.3)
        
        # Classification: Features selected vs accuracy
        df_class['cv_mean_score'] = pd.to_numeric(df_class['cv_mean_score'], errors='coerce')
        df_class = df_class.dropna(subset=['cv_mean_score'])
        axes[1, 0].scatter(df_class['n_features_selected'], df_class['cv_mean_score'],
                          s=80, alpha=0.6, color=COLORS['primary'])
        axes[1, 0].set_xlabel('Number of Features Selected')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].set_title('Classification: Features vs Accuracy')
        axes[1, 0].set_xscale('log')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Regression: Features selected vs R²
        df_reg['cv_mean_score'] = pd.to_numeric(df_reg['cv_mean_score'], errors='coerce')
        df_reg = df_reg.dropna(subset=['cv_mean_score'])
        axes[1, 1].scatter(df_reg['n_features_selected'], df_reg['cv_mean_score'],
                          s=80, alpha=0.6, color=COLORS['secondary'])
        axes[1, 1].set_xlabel('Number of Features Selected')
        axes[1, 1].set_ylabel('R² Score')
        axes[1, 1].set_title('Regression: Features vs R²')
        axes[1, 1].set_xscale('log')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_reduction.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Generated: feature_reduction.png")
    
    def plot_method_categories(self) -> None:
        """Plot performance by method category."""
        if self.classification is None or self.regression is None:
            return
        
        categories = {
            'Preprocessing': ['variance_threshold', 'drop_missing', 'drop_correlation'],
            'Statistical': ['anova', 'mutual_info', 'select_percentile', 'chi_square', 'information_gain', 'relieff'],
            'Model-Based': ['lasso', 'rfe', 'random_forest'],
            'Dimensionality': ['pca'],
        }
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Helper function to categorize methods
        def categorize_method(method_name):
            for cat, keywords in categories.items():
                if any(kw in method_name.lower() for kw in keywords):
                    return cat
            return 'Other'
        
        # Classification - score by category
        df_class = self.classification.copy()
        df_class['cv_mean_score'] = pd.to_numeric(df_class['cv_mean_score'], errors='coerce')
        df_class = df_class.dropna(subset=['cv_mean_score'])
        df_class['category'] = df_class['method_name'].apply(categorize_method)
        
        cat_scores_class = df_class.groupby('category')['cv_mean_score'].mean().sort_values()
        axes[0, 0].barh(range(len(cat_scores_class)), cat_scores_class.values,
                       color=[COLORS.get(cat.lower().replace('-', '_'), COLORS['primary']) 
                             for cat in cat_scores_class.index], alpha=0.7)
        axes[0, 0].set_yticks(range(len(cat_scores_class)))
        axes[0, 0].set_yticklabels(cat_scores_class.index)
        axes[0, 0].set_xlabel('Mean Accuracy')
        axes[0, 0].set_title('Classification: Average Score by Category')
        axes[0, 0].grid(axis='x', alpha=0.3)
        
        # Classification - time by category
        cat_times_class = df_class.groupby('category')['fit_time'].mean().sort_values()
        axes[0, 1].barh(range(len(cat_times_class)), cat_times_class.values,
                       color=[COLORS.get(cat.lower().replace('-', '_'), COLORS['primary']) 
                             for cat in cat_times_class.index], alpha=0.7)
        axes[0, 1].set_yticks(range(len(cat_times_class)))
        axes[0, 1].set_yticklabels(cat_times_class.index)
        axes[0, 1].set_xlabel('Mean Time (seconds)')
        axes[0, 1].set_title('Classification: Average Time by Category')
        axes[0, 1].set_xscale('log')
        axes[0, 1].grid(axis='x', alpha=0.3)
        
        # Regression - score by category
        df_reg = self.regression.copy()
        df_reg['cv_mean_score'] = pd.to_numeric(df_reg['cv_mean_score'], errors='coerce')
        df_reg = df_reg.dropna(subset=['cv_mean_score'])
        df_reg['category'] = df_reg['method_name'].apply(categorize_method)
        
        cat_scores_reg = df_reg.groupby('category')['cv_mean_score'].mean().sort_values()
        axes[1, 0].barh(range(len(cat_scores_reg)), cat_scores_reg.values,
                       color=[COLORS.get(cat.lower().replace('-', '_'), COLORS['secondary']) 
                             for cat in cat_scores_reg.index], alpha=0.7)
        axes[1, 0].set_yticks(range(len(cat_scores_reg)))
        axes[1, 0].set_yticklabels(cat_scores_reg.index)
        axes[1, 0].set_xlabel('Mean R² Score')
        axes[1, 0].set_title('Regression: Average Score by Category')
        axes[1, 0].grid(axis='x', alpha=0.3)
        
        # Regression - time by category
        cat_times_reg = df_reg.groupby('category')['fit_time'].mean().sort_values()
        axes[1, 1].barh(range(len(cat_times_reg)), cat_times_reg.values,
                       color=[COLORS.get(cat.lower().replace('-', '_'), COLORS['secondary']) 
                             for cat in cat_times_reg.index], alpha=0.7)
        axes[1, 1].set_yticks(range(len(cat_times_reg)))
        axes[1, 1].set_yticklabels(cat_times_reg.index)
        axes[1, 1].set_xlabel('Mean Time (seconds)')
        axes[1, 1].set_title('Regression: Average Time by Category')
        axes[1, 1].set_xscale('log')
        axes[1, 1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'method_categories.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Generated: method_categories.png")
    
    def plot_combination_analysis(self) -> None:
        """Plot combination method analysis."""
        if self.combo_categorical is None or self.combo_continuous is None:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Categorical combinations - time
        df_cat = self.combo_categorical.copy().sort_values('total_time')
        axes[0, 0].barh(range(len(df_cat)), df_cat['total_time'],
                       color=COLORS['tertiary'], alpha=0.7)
        axes[0, 0].set_yticks(range(len(df_cat)))
        axes[0, 0].set_yticklabels(df_cat['combination_name'], fontsize=7)
        axes[0, 0].set_xlabel('Time (seconds)')
        axes[0, 0].set_title('Categorical Combinations: Runtime')
        axes[0, 0].set_xscale('log')
        axes[0, 0].grid(axis='x', alpha=0.3)
        
        # Categorical combinations - reduction
        df_cat_red = df_cat.sort_values('reduction_ratio', ascending=False)
        axes[0, 1].barh(range(len(df_cat_red)), df_cat_red['reduction_ratio'] * 100,
                       color=COLORS['success'], alpha=0.7)
        axes[0, 1].set_yticks(range(len(df_cat_red)))
        axes[0, 1].set_yticklabels(df_cat_red['combination_name'], fontsize=7)
        axes[0, 1].set_xlabel('Reduction %')
        axes[0, 1].set_title('Categorical Combinations: Feature Reduction')
        axes[0, 1].grid(axis='x', alpha=0.3)
        
        # Continuous combinations - time
        df_cont = self.combo_continuous.copy().sort_values('total_time')
        axes[1, 0].barh(range(len(df_cont)), df_cont['total_time'],
                       color=COLORS['quaternary'], alpha=0.7)
        axes[1, 0].set_yticks(range(len(df_cont)))
        axes[1, 0].set_yticklabels(df_cont['combination_name'], fontsize=7)
        axes[1, 0].set_xlabel('Time (seconds)')
        axes[1, 0].set_title('Continuous Combinations: Runtime')
        axes[1, 0].set_xscale('log')
        axes[1, 0].grid(axis='x', alpha=0.3)
        
        # Continuous combinations - reduction
        df_cont_red = df_cont.sort_values('reduction_ratio', ascending=False)
        axes[1, 1].barh(range(len(df_cont_red)), df_cont_red['reduction_ratio'] * 100,
                       color=COLORS['warning'], alpha=0.7)
        axes[1, 1].set_yticks(range(len(df_cont_red)))
        axes[1, 1].set_yticklabels(df_cont_red['combination_name'], fontsize=7)
        axes[1, 1].set_xlabel('Reduction %')
        axes[1, 1].set_title('Continuous Combinations: Feature Reduction')
        axes[1, 1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'combination_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Generated: combination_analysis.png")
    
    def plot_summary_dashboard(self) -> None:
        """Create a comprehensive summary dashboard."""
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Top performers classification
        ax1 = fig.add_subplot(gs[0, :2])
        if self.classification is not None:
            df = self.classification.copy()
            df['cv_mean_score'] = pd.to_numeric(df['cv_mean_score'], errors='coerce')
            df = df.dropna(subset=['cv_mean_score']).nlargest(10, 'cv_mean_score')
            ax1.barh(range(len(df)), df['cv_mean_score'], color=COLORS['primary'], alpha=0.7)
            ax1.set_yticks(range(len(df)))
            ax1.set_yticklabels(df['method_name'], fontsize=9)
            ax1.set_xlabel('Accuracy')
            ax1.set_title('Top 10 Classification Methods', fontweight='bold')
            ax1.grid(axis='x', alpha=0.3)
        
        # Top performers regression
        ax2 = fig.add_subplot(gs[0, 2])
        if self.regression is not None:
            df = self.regression.copy()
            df['cv_mean_score'] = pd.to_numeric(df['cv_mean_score'], errors='coerce')
            df = df.dropna(subset=['cv_mean_score']).nlargest(10, 'cv_mean_score')
            ax2.barh(range(len(df)), df['cv_mean_score'], color=COLORS['secondary'], alpha=0.7)
            ax2.set_yticks(range(len(df)))
            ax2.set_yticklabels(df['method_name'], fontsize=8)
            ax2.set_xlabel('R² Score')
            ax2.set_title('Top 10 Regression', fontweight='bold')
            ax2.grid(axis='x', alpha=0.3)
        
        # Speed comparison
        ax3 = fig.add_subplot(gs[1, :])
        if self.classification is not None and self.regression is not None:
            df_class = self.classification.copy().nsmallest(10, 'fit_time')
            df_reg = self.regression.copy().nsmallest(10, 'fit_time')
            
            x = np.arange(10)
            width = 0.35
            
            ax3.bar(x - width/2, df_class['fit_time'], width, label='Classification',
                   color=COLORS['primary'], alpha=0.7)
            ax3.bar(x + width/2, df_reg['fit_time'], width, label='Regression',
                   color=COLORS['secondary'], alpha=0.7)
            
            ax3.set_xlabel('Methods')
            ax3.set_ylabel('Time (seconds)')
            ax3.set_title('Fastest Methods Comparison', fontweight='bold')
            ax3.set_xticks(x)
            ax3.set_xticklabels([f"{i+1}" for i in range(10)])
            ax3.legend()
            ax3.set_yscale('log')
            ax3.grid(axis='y', alpha=0.3)
        
        # Feature reduction distribution
        ax4 = fig.add_subplot(gs[2, :2])
        if self.classification is not None and self.regression is not None:
            bins = np.linspace(0, 1, 20)
            ax4.hist(self.classification['reduction_ratio'], bins=bins, alpha=0.5,
                    label='Classification', color=COLORS['primary'])
            ax4.hist(self.regression['reduction_ratio'], bins=bins, alpha=0.5,
                    label='Regression', color=COLORS['secondary'])
            ax4.set_xlabel('Reduction Ratio')
            ax4.set_ylabel('Frequency')
            ax4.set_title('Feature Reduction Distribution', fontweight='bold')
            ax4.legend()
            ax4.grid(alpha=0.3)
        
        # Statistics summary
        ax5 = fig.add_subplot(gs[2, 2])
        ax5.axis('off')
        
        stats_text = "SUMMARY STATISTICS\n" + "="*30 + "\n\n"
        
        if self.classification is not None:
            df = self.classification.copy()
            df['cv_mean_score'] = pd.to_numeric(df['cv_mean_score'], errors='coerce')
            df = df.dropna(subset=['cv_mean_score'])
            stats_text += f"Classification:\n"
            stats_text += f"  Methods: {len(df)}\n"
            stats_text += f"  Avg Acc: {df['cv_mean_score'].mean():.4f}\n"
            stats_text += f"  Best: {df['cv_mean_score'].max():.4f}\n"
            stats_text += f"  Avg Time: {df['fit_time'].mean():.1f}s\n\n"
        
        if self.regression is not None:
            df = self.regression.copy()
            df['cv_mean_score'] = pd.to_numeric(df['cv_mean_score'], errors='coerce')
            df = df.dropna(subset=['cv_mean_score'])
            stats_text += f"Regression:\n"
            stats_text += f"  Methods: {len(df)}\n"
            stats_text += f"  Avg R²: {df['cv_mean_score'].mean():.4f}\n"
            stats_text += f"  Best: {df['cv_mean_score'].max():.4f}\n"
            stats_text += f"  Avg Time: {df['fit_time'].mean():.1f}s\n\n"
        
        if self.combo_categorical is not None:
            stats_text += f"Combinations:\n"
            stats_text += f"  Categorical: {len(self.combo_categorical)}\n"
            stats_text += f"  Continuous: {len(self.combo_continuous)}\n"
        
        ax5.text(0.1, 0.9, stats_text, transform=ax5.transAxes,
                fontsize=10, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        fig.suptitle('SCANB Comprehensive Results Dashboard', fontsize=16, fontweight='bold', y=0.98)
        
        plt.savefig(self.output_dir / 'summary_dashboard.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Generated: summary_dashboard.png")
    
    def generate_all_visualizations(self) -> None:
        """Generate all visualizations."""
        print("\n" + "=" * 70)
        print("📊 GENERATING VISUALIZATIONS")
        print("=" * 70)
        print()
        
        self.plot_accuracy_comparison()
        self.plot_speed_comparison()
        self.plot_pareto_fronts()
        self.plot_feature_reduction()
        self.plot_method_categories()
        self.plot_combination_analysis()
        self.plot_summary_dashboard()
        
        print("\n" + "=" * 70)
        print(f"✅ ALL VISUALIZATIONS COMPLETE")
        print("=" * 70)
        print(f"\n📁 Figures saved to: {self.output_dir}")
        print(f"\nGenerated {len(list(self.output_dir.glob('*.png')))} publication-quality figures.")
        print()


def main():
    """Main visualization function."""
    print("\n" + "=" * 70)
    print("🎨 SCANB RESULTS VISUALIZATION")
    print("=" * 70)
    print()
    
    visualizer = SCANBVisualizer()
    visualizer.generate_all_visualizations()
    
    print("📊 All visualizations complete!")
    print()


if __name__ == "__main__":
    main()

