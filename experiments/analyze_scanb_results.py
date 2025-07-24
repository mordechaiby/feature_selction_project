"""
Comprehensive Analysis Script for SCANB Experiment Results

This script analyzes the results from the comprehensive SCANB testing:
- Individual method performance (classification and regression)
- Method combination performance
- Feature reduction patterns
- Computational efficiency analysis
- Statistical comparisons

Generates summary reports, statistical analyses, and data for visualization.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Tuple
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class SCANBResultsAnalyzer:
    """Analyzes comprehensive SCANB experiment results."""
    
    def __init__(self, results_dir: str = "experiments/scanb_results"):
        """
        Initialize analyzer.
        
        Args:
            results_dir: Directory containing SCANB results
        """
        self.results_dir = Path(results_dir)
        self.individual_classification = None
        self.individual_regression = None
        self.combinations_categorical = None
        self.combinations_continuous = None
        
    def load_all_results(self) -> None:
        """Load all SCANB results from disk."""
        print("=" * 70)
        print("📂 LOADING SCANB RESULTS")
        print("=" * 70)
        
        # Find result directories
        classification_dirs = list(self.results_dir.glob("scanb_individual_classification_*"))
        regression_dirs = list(self.results_dir.glob("scanb_individual_regression_*"))
        combo_cat_dirs = list(self.results_dir.glob("scanb_combinations_categorical_*"))
        combo_cont_dirs = list(self.results_dir.glob("scanb_combinations_continuous_*"))
        
        # Load individual classification results
        if classification_dirs:
            latest_class = max(classification_dirs, key=lambda p: p.name)
            csv_path = latest_class / "individual_methods_results.csv"
            if csv_path.exists():
                self.individual_classification = pd.read_csv(csv_path)
                print(f"✅ Loaded individual classification: {len(self.individual_classification)} methods")
        
        # Load individual regression results
        if regression_dirs:
            latest_reg = max(regression_dirs, key=lambda p: p.name)
            csv_path = latest_reg / "individual_methods_results.csv"
            if csv_path.exists():
                self.individual_regression = pd.read_csv(csv_path)
                print(f"✅ Loaded individual regression: {len(self.individual_regression)} methods")
        
        # Load categorical combinations
        if combo_cat_dirs:
            latest_combo_cat = max(combo_cat_dirs, key=lambda p: p.name)
            csv_path = latest_combo_cat / "combination_results.csv"
            if csv_path.exists():
                self.combinations_categorical = pd.read_csv(csv_path)
                print(f"✅ Loaded categorical combinations: {len(self.combinations_categorical)} combinations")
        
        # Load continuous combinations
        if combo_cont_dirs:
            latest_combo_cont = max(combo_cont_dirs, key=lambda p: p.name)
            csv_path = latest_combo_cont / "combination_results.csv"
            if csv_path.exists():
                self.combinations_continuous = pd.read_csv(csv_path)
                print(f"✅ Loaded continuous combinations: {len(self.combinations_continuous)} combinations")
        
        print()
    
    def analyze_individual_methods(self) -> Dict:
        """Analyze individual method performance."""
        print("=" * 70)
        print("📊 INDIVIDUAL METHOD ANALYSIS")
        print("=" * 70)
        
        results = {}
        
        # Classification analysis
        if self.individual_classification is not None:
            df = self.individual_classification
            successful = df[df['status'] == 'success'].copy()
            
            print("\n🎯 CLASSIFICATION (PAM50 - 5 classes)")
            print("-" * 70)
            print(f"Total methods tested: {len(df)}")
            print(f"Successful: {len(successful)}")
            print(f"Failed: {len(df) - len(successful)}")
            
            if len(successful) > 0:
                # Convert scores to numeric
                successful['cv_mean_score'] = pd.to_numeric(successful['cv_mean_score'], errors='coerce')
                successful = successful.dropna(subset=['cv_mean_score'])
                
                # Top 5 by accuracy
                top_5_acc = successful.nlargest(5, 'cv_mean_score')
                print("\n🏆 TOP 5 BY ACCURACY:")
                for idx, row in top_5_acc.iterrows():
                    print(f"   {row['method_name']:25s} | "
                          f"Acc: {row['cv_mean_score']:.4f} ± {row['cv_std_score']:.4f} | "
                          f"Features: {int(row['n_features_selected']):5d} | "
                          f"Time: {row['fit_time']:6.2f}s")
                
                # Top 5 fastest
                top_5_fast = successful.nsmallest(5, 'fit_time')
                print("\n⚡ TOP 5 FASTEST:")
                for idx, row in top_5_fast.iterrows():
                    print(f"   {row['method_name']:25s} | "
                          f"Time: {row['fit_time']:6.2f}s | "
                          f"Acc: {row['cv_mean_score']:.4f} | "
                          f"Features: {int(row['n_features_selected']):5d}")
                
                # Best balance (Pareto optimal)
                successful['score_per_second'] = successful['cv_mean_score'] / (successful['fit_time'] + 0.1)
                top_balance = successful.nlargest(5, 'score_per_second')
                print("\n⚖️  BEST ACCURACY/SPEED BALANCE:")
                for idx, row in top_balance.iterrows():
                    print(f"   {row['method_name']:25s} | "
                          f"Score/s: {row['score_per_second']:.4f} | "
                          f"Acc: {row['cv_mean_score']:.4f} | "
                          f"Time: {row['fit_time']:6.2f}s")
                
                results['classification'] = {
                    'total': len(df),
                    'successful': len(successful),
                    'top_accuracy': top_5_acc.to_dict('records'),
                    'top_speed': top_5_fast.to_dict('records'),
                    'top_balance': top_balance.to_dict('records'),
                    'mean_accuracy': float(successful['cv_mean_score'].mean()),
                    'median_time': float(successful['fit_time'].median()),
                }
        
        # Regression analysis
        if self.individual_regression is not None:
            df = self.individual_regression
            successful = df[df['status'] == 'success'].copy()
            
            print("\n\n🎯 REGRESSION (Lympho - Continuous)")
            print("-" * 70)
            print(f"Total methods tested: {len(df)}")
            print(f"Successful: {len(successful)}")
            print(f"Failed: {len(df) - len(successful)}")
            
            if len(successful) > 0:
                # Convert scores to numeric
                successful['cv_mean_score'] = pd.to_numeric(successful['cv_mean_score'], errors='coerce')
                successful = successful.dropna(subset=['cv_mean_score'])
                
                # Top 5 by R²
                top_5_r2 = successful.nlargest(5, 'cv_mean_score')
                print("\n🏆 TOP 5 BY R² SCORE:")
                for idx, row in top_5_r2.iterrows():
                    print(f"   {row['method_name']:25s} | "
                          f"R²: {row['cv_mean_score']:.4f} ± {row['cv_std_score']:.4f} | "
                          f"Features: {int(row['n_features_selected']):5d} | "
                          f"Time: {row['fit_time']:6.2f}s")
                
                # Top 5 fastest
                top_5_fast = successful.nsmallest(5, 'fit_time')
                print("\n⚡ TOP 5 FASTEST:")
                for idx, row in top_5_fast.iterrows():
                    print(f"   {row['method_name']:25s} | "
                          f"Time: {row['fit_time']:6.2f}s | "
                          f"R²: {row['cv_mean_score']:.4f} | "
                          f"Features: {int(row['n_features_selected']):5d}")
                
                results['regression'] = {
                    'total': len(df),
                    'successful': len(successful),
                    'top_r2': top_5_r2.to_dict('records'),
                    'top_speed': top_5_fast.to_dict('records'),
                    'mean_r2': float(successful['cv_mean_score'].mean()),
                    'median_time': float(successful['fit_time'].median()),
                }
        
        print()
        return results
    
    def analyze_feature_reduction(self) -> Dict:
        """Analyze feature reduction patterns."""
        print("=" * 70)
        print("🔍 FEATURE REDUCTION ANALYSIS")
        print("=" * 70)
        
        results = {}
        
        for name, df in [
            ("Classification", self.individual_classification),
            ("Regression", self.individual_regression)
        ]:
            if df is None:
                continue
            
            successful = df[df['status'] == 'success'].copy()
            if len(successful) == 0:
                continue
            
            print(f"\n📊 {name.upper()}")
            print("-" * 70)
            
            successful['reduction_ratio'] = pd.to_numeric(successful['reduction_ratio'], errors='coerce')
            
            print(f"Average reduction: {successful['reduction_ratio'].mean():.1%}")
            print(f"Median reduction: {successful['reduction_ratio'].median():.1%}")
            print(f"Min reduction: {successful['reduction_ratio'].min():.1%}")
            print(f"Max reduction: {successful['reduction_ratio'].max():.1%}")
            
            # Methods by reduction level
            low_reduction = successful[successful['reduction_ratio'] < 0.25]
            medium_reduction = successful[(successful['reduction_ratio'] >= 0.25) & (successful['reduction_ratio'] < 0.75)]
            high_reduction = successful[successful['reduction_ratio'] >= 0.75]
            
            print(f"\nMethods by reduction level:")
            print(f"  Low (<25%): {len(low_reduction)} methods")
            print(f"  Medium (25-75%): {len(medium_reduction)} methods")
            print(f"  High (>75%): {len(high_reduction)} methods")
            
            results[name.lower()] = {
                'mean_reduction': float(successful['reduction_ratio'].mean()),
                'median_reduction': float(successful['reduction_ratio'].median()),
                'low_count': len(low_reduction),
                'medium_count': len(medium_reduction),
                'high_count': len(high_reduction),
            }
        
        print()
        return results
    
    def analyze_method_categories(self) -> Dict:
        """Analyze performance by method category."""
        print("=" * 70)
        print("📑 METHOD CATEGORY ANALYSIS")
        print("=" * 70)
        
        # Define method categories
        categories = {
            'preprocessing': ['variance_threshold', 'drop_missing', 'drop_correlation'],
            'statistical': ['anova', 'mutual_info', 'select_percentile', 'chi_square', 'information_gain', 'relieff'],
            'model_based': ['lasso', 'rfe', 'random_forest'],
            'dimensionality': ['pca'],
        }
        
        results = {}
        
        for task_name, df in [
            ("Classification", self.individual_classification),
            ("Regression", self.individual_regression)
        ]:
            if df is None:
                continue
            
            successful = df[df['status'] == 'success'].copy()
            if len(successful) == 0:
                continue
            
            successful['cv_mean_score'] = pd.to_numeric(successful['cv_mean_score'], errors='coerce')
            successful = successful.dropna(subset=['cv_mean_score'])
            
            print(f"\n📊 {task_name.upper()}")
            print("-" * 70)
            
            category_stats = {}
            for cat_name, keywords in categories.items():
                # Find methods in this category
                mask = successful['method_name'].str.contains('|'.join(keywords), case=False)
                cat_methods = successful[mask]
                
                if len(cat_methods) > 0:
                    print(f"\n{cat_name.upper()}:")
                    print(f"  Methods: {len(cat_methods)}")
                    print(f"  Avg score: {cat_methods['cv_mean_score'].mean():.4f}")
                    print(f"  Avg time: {cat_methods['fit_time'].mean():.2f}s")
                    print(f"  Avg reduction: {cat_methods['reduction_ratio'].mean():.1%}")
                    
                    category_stats[cat_name] = {
                        'count': len(cat_methods),
                        'mean_score': float(cat_methods['cv_mean_score'].mean()),
                        'mean_time': float(cat_methods['fit_time'].mean()),
                        'mean_reduction': float(cat_methods['reduction_ratio'].mean()),
                    }
            
            results[task_name.lower()] = category_stats
        
        print()
        return results
    
    def analyze_combinations(self) -> Dict:
        """Analyze method combination performance."""
        print("=" * 70)
        print("🔗 METHOD COMBINATION ANALYSIS")
        print("=" * 70)
        
        results = {}
        
        for task_name, df in [
            ("Categorical", self.combinations_categorical),
            ("Continuous", self.combinations_continuous)
        ]:
            if df is None:
                continue
            
            successful = df[df['status'] == 'success'].copy()
            
            print(f"\n📊 {task_name.upper()} COMBINATIONS")
            print("-" * 70)
            print(f"Total combinations tested: {len(df)}")
            print(f"Successful: {len(successful)}")
            
            if len(successful) > 0:
                print(f"\nAverage runtime: {successful['total_time'].mean():.2f}s")
                print(f"Median runtime: {successful['total_time'].median():.2f}s")
                print(f"Avg reduction: {successful['reduction_ratio'].mean():.1%}")
                
                # Fastest combinations
                top_5_fast = successful.nsmallest(5, 'total_time')
                print("\n⚡ TOP 5 FASTEST COMBINATIONS:")
                for idx, row in top_5_fast.iterrows():
                    print(f"   {row['combination_name']:35s} | "
                          f"Time: {row['total_time']:7.2f}s | "
                          f"Features: {int(row['n_features_selected']):5d}")
                
                # Most aggressive reduction
                top_5_reduction = successful.nlargest(5, 'reduction_ratio')
                print("\n🗜️  MOST AGGRESSIVE REDUCTION:")
                for idx, row in top_5_reduction.iterrows():
                    print(f"   {row['combination_name']:35s} | "
                          f"Reduction: {row['reduction_ratio']:5.1%} | "
                          f"Features: {int(row['n_features_selected']):5d}")
                
                results[task_name.lower()] = {
                    'total': len(df),
                    'successful': len(successful),
                    'mean_time': float(successful['total_time'].mean()),
                    'median_time': float(successful['total_time'].median()),
                    'mean_reduction': float(successful['reduction_ratio'].mean()),
                    'top_fast': top_5_fast[['combination_name', 'total_time', 'n_features_selected']].to_dict('records'),
                    'top_reduction': top_5_reduction[['combination_name', 'reduction_ratio', 'n_features_selected']].to_dict('records'),
                }
        
        print()
        return results
    
    def generate_summary_report(self, output_dir: str = "experiments/scanb_analysis") -> None:
        """Generate comprehensive summary report."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print("=" * 70)
        print("📝 GENERATING SUMMARY REPORT")
        print("=" * 70)
        
        # Collect all analyses
        summary = {
            'timestamp': datetime.now().isoformat(),
            'individual_methods': self.analyze_individual_methods(),
            'feature_reduction': self.analyze_feature_reduction(),
            'method_categories': self.analyze_method_categories(),
            'combinations': self.analyze_combinations(),
        }
        
        # Save JSON summary
        json_path = output_dir / "scanb_analysis_summary.json"
        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"\n✅ Saved JSON summary: {json_path}")
        
        # Generate markdown report
        md_path = output_dir / "SCANB_ANALYSIS_REPORT.md"
        self._generate_markdown_report(summary, md_path)
        print(f"✅ Saved markdown report: {md_path}")
        
        # Export cleaned CSVs for visualization
        self._export_clean_csvs(output_dir)
        print(f"✅ Exported clean CSVs to: {output_dir}")
        
        print("\n" + "=" * 70)
        print("✅ ANALYSIS COMPLETE")
        print("=" * 70)
    
    def _generate_markdown_report(self, summary: Dict, output_path: Path) -> None:
        """Generate markdown report from summary."""
        with open(output_path, 'w') as f:
            f.write("# SCANB Comprehensive Test Results - Analysis Report\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("---\n\n")
            
            # Individual methods
            if 'individual_methods' in summary:
                f.write("## Individual Method Performance\n\n")
                
                if 'classification' in summary['individual_methods']:
                    cls = summary['individual_methods']['classification']
                    f.write("### Classification (PAM50 - 5 classes)\n\n")
                    f.write(f"- Total methods: {cls['total']}\n")
                    f.write(f"- Successful: {cls['successful']}\n")
                    f.write(f"- Mean accuracy: {cls['mean_accuracy']:.4f}\n")
                    f.write(f"- Median runtime: {cls['median_time']:.2f}s\n\n")
                    
                    f.write("#### Top 5 by Accuracy\n\n")
                    f.write("| Rank | Method | Accuracy | Features | Time (s) |\n")
                    f.write("|------|--------|----------|----------|----------|\n")
                    for i, method in enumerate(cls['top_accuracy'][:5], 1):
                        f.write(f"| {i} | {method['method_name']} | "
                               f"{method['cv_mean_score']:.4f} | "
                               f"{int(method['n_features_selected'])} | "
                               f"{method['fit_time']:.2f} |\n")
                    f.write("\n")
                
                if 'regression' in summary['individual_methods']:
                    reg = summary['individual_methods']['regression']
                    f.write("### Regression (Lympho - Continuous)\n\n")
                    f.write(f"- Total methods: {reg['total']}\n")
                    f.write(f"- Successful: {reg['successful']}\n")
                    f.write(f"- Mean R²: {reg['mean_r2']:.4f}\n")
                    f.write(f"- Median runtime: {reg['median_time']:.2f}s\n\n")
                    
                    f.write("#### Top 5 by R² Score\n\n")
                    f.write("| Rank | Method | R² Score | Features | Time (s) |\n")
                    f.write("|------|--------|----------|----------|----------|\n")
                    for i, method in enumerate(reg['top_r2'][:5], 1):
                        f.write(f"| {i} | {method['method_name']} | "
                               f"{method['cv_mean_score']:.4f} | "
                               f"{int(method['n_features_selected'])} | "
                               f"{method['fit_time']:.2f} |\n")
                    f.write("\n")
            
            f.write("---\n\n")
            f.write("*Analysis generated by analyze_scanb_results.py*\n")
    
    def _export_clean_csvs(self, output_dir: Path) -> None:
        """Export cleaned CSVs for visualization."""
        if self.individual_classification is not None:
            clean_df = self.individual_classification[self.individual_classification['status'] == 'success'].copy()
            clean_df.to_csv(output_dir / "individual_classification_clean.csv", index=False)
        
        if self.individual_regression is not None:
            clean_df = self.individual_regression[self.individual_regression['status'] == 'success'].copy()
            clean_df.to_csv(output_dir / "individual_regression_clean.csv", index=False)
        
        if self.combinations_categorical is not None:
            clean_df = self.combinations_categorical[self.combinations_categorical['status'] == 'success'].copy()
            # Select key columns only (combinations CSV is huge)
            key_cols = ['combination_name', 'description', 'status', 'n_features_original', 
                       'n_features_selected', 'reduction_ratio', 'total_time']
            if all(col in clean_df.columns for col in key_cols):
                clean_df = clean_df[key_cols]
            clean_df.to_csv(output_dir / "combinations_categorical_clean.csv", index=False)
        
        if self.combinations_continuous is not None:
            clean_df = self.combinations_continuous[self.combinations_continuous['status'] == 'success'].copy()
            key_cols = ['combination_name', 'description', 'status', 'n_features_original', 
                       'n_features_selected', 'reduction_ratio', 'total_time']
            if all(col in clean_df.columns for col in key_cols):
                clean_df = clean_df[key_cols]
            clean_df.to_csv(output_dir / "combinations_continuous_clean.csv", index=False)


def main():
    """Main analysis function."""
    print("\n" + "=" * 70)
    print("🧬 SCANB COMPREHENSIVE TEST RESULTS - ANALYSIS")
    print("=" * 70)
    print()
    
    # Initialize analyzer
    analyzer = SCANBResultsAnalyzer()
    
    # Load results
    analyzer.load_all_results()
    
    # Generate comprehensive analysis
    analyzer.generate_summary_report()
    
    print("\n📊 Analysis complete! Check experiments/scanb_analysis/ for results.")
    print()


if __name__ == "__main__":
    main()

