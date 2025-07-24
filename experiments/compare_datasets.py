"""
Cross-Dataset Comparison Analysis

Compares feature selection method performance across SCANB (genomics)
and 20 Newsgroups (text classification) datasets.

Analyzes:
- Method ranking consistency
- Generalization patterns
- Domain-specific vs. robust methods
- Performance correlations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import spearmanr, kendalltau
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Publication quality settings
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'sans-serif'


class CrossDatasetAnalyzer:
    """Analyzes and compares results across datasets."""
    
    def __init__(self, scanb_dir: str, external_dir: str, output_dir: str):
        """
        Initialize analyzer.
        
        Args:
            scanb_dir: Directory with SCANB results
            external_dir: Directory with external validation results
            output_dir: Directory to save comparison results
        """
        self.scanb_dir = Path(scanb_dir)
        self.external_dir = Path(external_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.scanb_class = None
        self.scanb_reg = None
        self.external = None
        self.comparison = None
    
    def load_data(self):
        """Load results from both datasets."""
        print("=" * 70)
        print("📂 LOADING RESULTS")
        print("=" * 70)
        
        # Load SCANB classification results
        scanb_class_file = self.scanb_dir / "individual_classification_clean.csv"
        if scanb_class_file.exists():
            self.scanb_class = pd.read_csv(scanb_class_file)
            print(f"✅ Loaded SCANB Classification: {len(self.scanb_class)} methods")
        
        # Load SCANB regression results  
        scanb_reg_file = self.scanb_dir / "individual_regression_clean.csv"
        if scanb_reg_file.exists():
            self.scanb_reg = pd.read_csv(scanb_reg_file)
            print(f"✅ Loaded SCANB Regression: {len(self.scanb_reg)} methods")
        
        # Load external (20 Newsgroups) results
        external_file = self.external_dir / "external_validation_results.csv"
        if external_file.exists():
            self.external = pd.read_csv(external_file)
            # Filter successful methods only
            self.external = self.external[self.external['status'] == 'success'].copy()
            print(f"✅ Loaded 20 Newsgroups: {len(self.external)} methods")
        
        print()
    
    def create_comparison_table(self):
        """Create unified comparison table."""
        print("=" * 70)
        print("📊 CREATING COMPARISON TABLE")
        print("=" * 70)
        
        # Get common methods
        scanb_methods = set(self.scanb_class['method_name'].values)
        external_methods = set(self.external['method_name'].values)
        common_methods = scanb_methods.intersection(external_methods)
        
        print(f"Common methods across datasets: {len(common_methods)}")
        print()
        
        # Build comparison dataframe
        comparison_data = []
        
        for method in common_methods:
            # Get SCANB classification performance
            scanb_c = self.scanb_class[self.scanb_class['method_name'] == method]
            scanb_acc = float(scanb_c['cv_mean_score'].values[0]) if len(scanb_c) > 0 else None
            scanb_time = float(scanb_c['fit_time'].values[0]) if len(scanb_c) > 0 else None
            scanb_features = int(scanb_c['n_features_selected'].values[0]) if len(scanb_c) > 0 else None
            
            # Get external performance
            ext = self.external[self.external['method_name'] == method]
            ext_acc = float(ext['cv_mean_score'].values[0]) if len(ext) > 0 else None
            ext_time = float(ext['fit_time'].values[0]) if len(ext) > 0 else None
            ext_features = int(ext['n_features_selected'].values[0]) if len(ext) > 0 else None
            
            comparison_data.append({
                'method': method,
                'scanb_accuracy': scanb_acc,
                'scanb_time': scanb_time,
                'scanb_features': scanb_features,
                'external_accuracy': ext_acc,
                'external_time': ext_time,
                'external_features': ext_features,
            })
        
        self.comparison = pd.DataFrame(comparison_data)
        
        # Add rankings
        self.comparison['scanb_rank'] = self.comparison['scanb_accuracy'].rank(ascending=False)
        self.comparison['external_rank'] = self.comparison['external_accuracy'].rank(ascending=False)
        self.comparison['rank_diff'] = abs(self.comparison['scanb_rank'] - self.comparison['external_rank'])
        
        # Save comparison table
        csv_path = self.output_dir / "cross_dataset_comparison.csv"
        self.comparison.to_csv(csv_path, index=False)
        print(f"✅ Saved comparison table: {csv_path}")
        print()
        
        return self.comparison
    
    def analyze_ranking_correlation(self):
        """Analyze ranking correlation across datasets."""
        print("=" * 70)
        print("📈 RANKING CORRELATION ANALYSIS")
        print("=" * 70)
        
        # Filter out methods with missing scores
        valid = self.comparison.dropna(subset=['scanb_accuracy', 'external_accuracy'])
        
        if len(valid) == 0:
            print("⚠️  No common methods with valid scores")
            return None
        
        # Calculate correlations
        spearman_corr, spearman_p = spearmanr(
            valid['scanb_accuracy'], 
            valid['external_accuracy']
        )
        
        kendall_corr, kendall_p = kendalltau(
            valid['scanb_accuracy'],
            valid['external_accuracy']
        )
        
        print(f"Spearman correlation: {spearman_corr:.3f} (p={spearman_p:.4f})")
        print(f"Kendall's tau: {kendall_corr:.3f} (p={kendall_p:.4f})")
        print()
        
        # Interpret correlation
        if spearman_corr > 0.7:
            interpretation = "Strong positive correlation - methods generalize well"
        elif spearman_corr > 0.4:
            interpretation = "Moderate correlation - some generalization"
        elif spearman_corr > 0:
            interpretation = "Weak correlation - domain-specific performance"
        else:
            interpretation = "Negative/no correlation - highly domain-specific"
        
        print(f"Interpretation: {interpretation}")
        print()
        
        return {
            'spearman_r': float(spearman_corr),
            'spearman_p': float(spearman_p),
            'kendall_tau': float(kendall_corr),
            'kendall_p': float(kendall_p),
            'interpretation': interpretation,
            'n_methods': len(valid),
        }
    
    def identify_generalizing_methods(self):
        """Identify methods that generalize best."""
        print("=" * 70)
        print("🌟 GENERALIZATION ANALYSIS")
        print("=" * 70)
        
        valid = self.comparison.dropna(subset=['scanb_accuracy', 'external_accuracy'])
        
        # Calculate generalization score (average rank across datasets)
        valid = valid.copy()
        valid['avg_rank'] = (valid['scanb_rank'] + valid['external_rank']) / 2
        valid['min_accuracy'] = valid[['scanb_accuracy', 'external_accuracy']].min(axis=1)
        
        # Best generalizers (low avg rank = consistently high performance)
        best_generalizers = valid.nsmallest(5, 'avg_rank')
        
        print("🏆 TOP 5 GENERALIZING METHODS:")
        print("(Consistent high performance across both datasets)")
        print()
        for idx, row in best_generalizers.iterrows():
            print(f"   {row['method']:25s}")
            print(f"      SCANB:  Rank #{int(row['scanb_rank']):2d} | Acc: {row['scanb_accuracy']:.4f}")
            print(f"      Text:   Rank #{int(row['external_rank']):2d} | Acc: {row['external_accuracy']:.4f}")
            print(f"      Avg Rank: {row['avg_rank']:.1f}")
            print()
        
        # Most stable (low rank difference)
        most_stable = valid.nsmallest(5, 'rank_diff')
        
        print("📊 MOST STABLE METHODS:")
        print("(Similar ranking across datasets)")
        print()
        for idx, row in most_stable.iterrows():
            print(f"   {row['method']:25s} | Rank diff: {int(row['rank_diff'])}")
        
        print()
        
        # Domain specific (high rank difference)
        domain_specific = valid.nlargest(5, 'rank_diff')
        
        print("⚠️  DOMAIN-SPECIFIC METHODS:")
        print("(Performance varies significantly by domain)")
        print()
        for idx, row in domain_specific.iterrows():
            print(f"   {row['method']:25s} | Rank diff: {int(row['rank_diff'])}")
            print(f"      SCANB: #{int(row['scanb_rank'])} | Text: #{int(row['external_rank'])}")
        
        print()
        
        return {
            'best_generalizers': best_generalizers[['method', 'scanb_accuracy', 'external_accuracy', 'avg_rank']].to_dict('records'),
            'most_stable': most_stable[['method', 'rank_diff']].to_dict('records'),
            'domain_specific': domain_specific[['method', 'rank_diff']].to_dict('records'),
        }
    
    def create_visualizations(self):
        """Create comparison visualizations."""
        print("=" * 70)
        print("📊 GENERATING VISUALIZATIONS")
        print("=" * 70)
        
        figures_dir = self.output_dir / "figures"
        figures_dir.mkdir(exist_ok=True)
        
        valid = self.comparison.dropna(subset=['scanb_accuracy', 'external_accuracy'])
        
        # 1. Scatter plot: Accuracy correlation
        fig, ax = plt.subplots(figsize=(10, 8))
        
        scatter = ax.scatter(
            valid['scanb_accuracy'] * 100,
            valid['external_accuracy'] * 100,
            s=100, alpha=0.6, edgecolors='black', linewidth=0.5
        )
        
        # Annotate points
        for _, row in valid.iterrows():
            ax.annotate(
                row['method'],
                (row['scanb_accuracy'] * 100, row['external_accuracy'] * 100),
                fontsize=7, ha='right', va='bottom',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3)
            )
        
        # Add diagonal line
        min_acc = min(valid['scanb_accuracy'].min(), valid['external_accuracy'].min()) * 100
        max_acc = max(valid['scanb_accuracy'].max(), valid['external_accuracy'].max()) * 100
        ax.plot([min_acc, max_acc], [min_acc, max_acc], 'r--', alpha=0.5, label='Perfect correlation')
        
        ax.set_xlabel('SCANB Accuracy (%)', fontsize=12)
        ax.set_ylabel('20 Newsgroups Accuracy (%)', fontsize=12)
        ax.set_title('Cross-Dataset Performance Correlation', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(figures_dir / 'accuracy_correlation.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Created: accuracy_correlation.png")
        
        # 2. Ranking comparison
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Sort by SCANB rank
        plot_df = valid.sort_values('scanb_rank')
        x = np.arange(len(plot_df))
        width = 0.35
        
        ax.barh(x - width/2, plot_df['scanb_rank'], width, label='SCANB Rank', alpha=0.7)
        ax.barh(x + width/2, plot_df['external_rank'], width, label='20 Newsgroups Rank', alpha=0.7)
        
        ax.set_yticks(x)
        ax.set_yticklabels(plot_df['method'], fontsize=8)
        ax.set_xlabel('Rank (1=best)', fontsize=12)
        ax.set_title('Method Rankings Across Datasets', fontsize=14, fontweight='bold')
        ax.legend()
        ax.invert_xaxis()  # Lower rank (better) on right
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(figures_dir / 'ranking_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Created: ranking_comparison.png")
        
        # 3. Performance heatmap
        fig, ax = plt.subplots(figsize=(6, 10))
        
        heatmap_data = valid[['scanb_accuracy', 'external_accuracy']].T
        heatmap_data.columns = valid['method']
        
        sns.heatmap(
            heatmap_data * 100,
            annot=True, fmt='.1f', cmap='RdYlGn', 
            vmin=20, vmax=95,
            linewidths=0.5, ax=ax,
            cbar_kws={'label': 'Accuracy (%)'}
        )
        
        ax.set_yticklabels(['SCANB (Genomics)', '20 Newsgroups (Text)'], rotation=0)
        ax.set_title('Accuracy Heatmap', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(figures_dir / 'performance_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Created: performance_heatmap.png")
        
        print()
    
    def generate_report(self, correlation_stats, generalization_analysis):
        """Generate comprehensive comparison report."""
        print("=" * 70)
        print("📝 GENERATING COMPARISON REPORT")
        print("=" * 70)
        
        # Summary statistics
        summary = {
            'analysis_date': datetime.now().isoformat(),
            'datasets_compared': {
                'scanb': {
                    'name': 'SCANB Breast Cancer',
                    'domain': 'Genomics',
                    'n_samples': 3069,
                    'n_features': 30865,
                    'task': 'Classification (PAM50, 5 classes)',
                },
                'external': {
                    'name': '20 Newsgroups',
                    'domain': 'Text Classification',
                    'n_samples': 11314,
                    'n_features': 10000,
                    'task': 'Classification (20 classes)',
                }
            },
            'n_methods_compared': len(self.comparison),
            'correlation_analysis': correlation_stats,
            'generalization_analysis': generalization_analysis,
        }
        
        # Save JSON summary
        json_path = self.output_dir / "cross_dataset_summary.json"
        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"✅ Saved JSON summary: {json_path}")
        
        # Create markdown report
        md_path = self.output_dir / "CROSS_DATASET_COMPARISON.md"
        self._create_markdown_report(summary, md_path)
        print(f"✅ Saved markdown report: {md_path}")
        
        print()
    
    def _create_markdown_report(self, summary, output_path):
        """Create detailed markdown report."""
        with open(output_path, 'w') as f:
            f.write("# Cross-Dataset Comparison Analysis\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("---\n\n")
            
            f.write("## Datasets Compared\n\n")
            f.write("| Aspect | SCANB (Genomics) | 20 Newsgroups (Text) |\n")
            f.write("|--------|------------------|----------------------|\n")
            f.write("| **Domain** | Gene expression | Text classification |\n")
            f.write("| **Samples** | 3,069 | 11,314 |\n")
            f.write("| **Features** | 30,865 | 10,000 |\n")
            f.write("| **Classes** | 5 (PAM50 subtypes) | 20 (newsgroups) |\n")
            f.write("| **Task** | Classification | Classification |\n\n")
            
            f.write("---\n\n")
            
            f.write("## Correlation Analysis\n\n")
            corr = summary['correlation_analysis']
            f.write(f"- **Spearman Correlation:** {corr['spearman_r']:.3f} (p={corr['spearman_p']:.4f})\n")
            f.write(f"- **Kendall's Tau:** {corr['kendall_tau']:.3f} (p={corr['kendall_p']:.4f})\n")
            f.write(f"- **Methods Compared:** {corr['n_methods']}\n\n")
            f.write(f"**Interpretation:** {corr['interpretation']}\n\n")
            
            f.write("---\n\n")
            
            f.write("## Top Generalizing Methods\n\n")
            f.write("These methods perform consistently well across both datasets:\n\n")
            gen = summary['generalization_analysis']
            for i, method in enumerate(gen['best_generalizers'][:5], 1):
                f.write(f"{i}. **{method['method']}**\n")
                f.write(f"   - SCANB: {method['scanb_accuracy']:.4f}\n")
                f.write(f"   - 20 Newsgroups: {method['external_accuracy']:.4f}\n")
                f.write(f"   - Average Rank: {method['avg_rank']:.1f}\n\n")
            
            f.write("---\n\n")
            f.write("*Full analysis results available in JSON format and visualizations.*\n")
    
    def run_complete_analysis(self):
        """Run complete cross-dataset analysis."""
        print("\n" + "=" * 70)
        print("🔬 CROSS-DATASET COMPARISON ANALYSIS")
        print("=" * 70)
        print()
        
        self.load_data()
        self.create_comparison_table()
        correlation_stats = self.analyze_ranking_correlation()
        generalization_analysis = self.identify_generalizing_methods()
        self.create_visualizations()
        self.generate_report(correlation_stats, generalization_analysis)
        
        print("=" * 70)
        print("✅ CROSS-DATASET ANALYSIS COMPLETE")
        print("=" * 70)
        print(f"\n📁 Results saved to: {self.output_dir}")
        print()


def main():
    """Main function."""
    analyzer = CrossDatasetAnalyzer(
        scanb_dir="experiments/scanb_analysis",
        external_dir="experiments/external_results/20 Newsgroups",
        output_dir="experiments/cross_dataset_analysis"
    )
    
    analyzer.run_complete_analysis()


if __name__ == "__main__":
    main()

