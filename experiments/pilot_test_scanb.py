"""
Pilot test for SCANB comprehensive testing.

Tests first 3 methods from each category on full dataset,
comparing Dask vs standard processing.
"""

import sys
from pathlib import Path

# Add parent directory to path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

import signal
import time
from contextlib import contextmanager
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression, Ridge

from src.utils import create_selector
from src.implementations.pipelines import create_distributed_pipeline
from src.implementations.pipelines.basic import BasicPipeline, BasicPipelineStep


class TimeoutException(Exception):
    """Raised when operation times out."""
    pass


@contextmanager
def time_limit(seconds: int):
    """Context manager to limit execution time."""
    def signal_handler(signum, frame):
        raise TimeoutException(f"Timed out after {seconds} seconds")
    
    old_handler = signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def load_full_scanb_data(target_type='categorical'):
    """Load full SCANB dataset without prefiltering."""
    if target_type == 'categorical':
        print("📂 Loading SCANB Categorical (PAM50) - FULL DATASET")
        df = pd.read_csv('data/prepared_data/scanb_categorical.csv', index_col=0)
        target_col = 'PAM50'
        task = 'classification'
    else:
        print("📂 Loading SCANB Continuous (Lympho) - FULL DATASET")
        df = pd.read_csv('data/prepared_data/scanb_continuous.csv', index_col=0)
        target_col = 'Lympho'
        task = 'regression'
    
    print(f"   ✅ Loaded: {df.shape[0]} samples × {df.shape[1]-1} features")
    
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # Make non-negative for chi-square
    X_min = X.min().min()
    if X_min < 0:
        X = X - X_min + 0.01
        print(f"   🔧 Made features non-negative")
    
    print(f"   🎯 Target: {target_col} ({task})")
    print(f"   📊 Final: {X.shape[0]} samples × {X.shape[1]} features (NO PREFILTERING)")
    
    return X, y, task


def test_method_comparison(
    method_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str,
    timeout: int = 180
):
    """
    Test a method with both standard and Dask processing.
    
    Returns dict with results for both approaches.
    """
    print(f"\n{'='*70}")
    print(f"🔬 Testing: {method_name}")
    print(f"{'='*70}")
    
    result = {
        'method': method_name,
        'standard': {},
        'dask': {},
        'speedup': None,
    }
    
    # Test Standard Processing
    print("   📊 Standard Processing:")
    try:
        with time_limit(timeout):
            selector = create_selector(method_name, task_type, X.shape[1])
            
            start = time.time()
            transformed = selector.fit_transform(X, y)
            fit_time = time.time() - start
            
            X_selected = transformed.data
            n_features = X_selected.shape[1]
            
            # Quick CV
            if task_type == 'classification':
                model = LogisticRegression(max_iter=200, random_state=42)
                scoring = 'accuracy'
            else:
                model = Ridge(random_state=42)
                scoring = 'r2'
            
            cv_scores = cross_val_score(model, X_selected, y, cv=3, scoring=scoring, n_jobs=1)
            cv_mean = cv_scores.mean()
            
            print(f"      ⏱️  Time: {fit_time:.2f}s")
            print(f"      📊 Features: {X.shape[1]} → {n_features}")
            print(f"      🎯 CV {scoring}: {cv_mean:.4f}")
            
            result['standard'] = {
                'time': fit_time,
                'n_features': n_features,
                'cv_score': cv_mean,
                'status': 'success'
            }
        
    except TimeoutException:
        print(f"      ⏰ TIMEOUT after {timeout}s")
        result['standard'] = {'status': 'timeout'}
    except Exception as e:
        print(f"      ❌ Error: {str(e)[:100]}")
        result['standard'] = {'status': 'error', 'error': str(e)}
    
    # Test Dask Processing
    print("   🌐 Dask Processing (4 workers):")
    try:
        with time_limit(timeout):
            selector = create_selector(method_name, task_type, X.shape[1])
            
            # Create Dask pipeline with single step
            pipeline = create_distributed_pipeline(
                [selector],
                n_workers=4,
                scheduler='threads',
                timeout_per_step=timeout
            )
            
            start = time.time()
            pipeline_result = pipeline.run(X, y)
            fit_time = time.time() - start
            
            X_selected = pipeline_result.final_data
            n_features = X_selected.shape[1]
            
            # Quick CV
            if task_type == 'classification':
                model = LogisticRegression(max_iter=200, random_state=42)
                scoring = 'accuracy'
            else:
                model = Ridge(random_state=42)
                scoring = 'r2'
            
            cv_scores = cross_val_score(model, X_selected, y, cv=3, scoring=scoring, n_jobs=1)
            cv_mean = cv_scores.mean()
            
            print(f"      ⏱️  Time: {fit_time:.2f}s")
            print(f"      📊 Features: {X.shape[1]} → {n_features}")
            print(f"      🎯 CV {scoring}: {cv_mean:.4f}")
            
            result['dask'] = {
                'time': fit_time,
                'n_features': n_features,
                'cv_score': cv_mean,
                'status': 'success'
            }
            
            pipeline.close()
            
            # Calculate speedup
            if result['standard']['status'] == 'success' and result['dask']['status'] == 'success':
                speedup = result['standard']['time'] / result['dask']['time']
                result['speedup'] = speedup
                print(f"\n   ⚡ Speedup: {speedup:.2f}x")
    
    except TimeoutException:
        print(f"      ⏰ TIMEOUT after {timeout}s")
        result['dask'] = {'status': 'timeout'}
    except Exception as e:
        print(f"      ❌ Error: {str(e)[:100]}")
        result['dask'] = {'status': 'error', 'error': str(e)}
    
    return result


def main():
    """Run pilot test."""
    print("="*70)
    print("🧪 SCANB PILOT TEST - First 3 Methods per Category")
    print("="*70)
    print("Settings:")
    print("  • Full dataset (NO prefiltering)")
    print("  • 180-second timeout per method")
    print("  • Comparing Standard vs Dask (4 workers)")
    print("  • Both PAM50 (categorical) and Lympho (continuous)")
    print("="*70)
    
    # Define pilot methods (first 3 from each major category)
    pilot_methods = {
        'Preprocessing': ['variance_threshold', 'drop_missing', 'drop_correlation'],
        'Statistical': ['anova_small', 'anova_medium', 'mutual_info_small'],
        'Model-Based': ['lasso_strict', 'lasso_moderate', 'random_forest_small'],
    }
    
    all_results = {
        'categorical': [],
        'continuous': [],
    }
    
    # Test on Categorical (PAM50)
    print("\n" + "="*70)
    print("📊 PART 1: CATEGORICAL (PAM50) - 9 Methods")
    print("="*70)
    
    X_cat, y_cat, task_cat = load_full_scanb_data('categorical')
    
    for category, methods in pilot_methods.items():
        print(f"\n--- {category} Methods ---")
        for method in methods:
            result = test_method_comparison(method, X_cat, y_cat, task_cat, timeout=180)
            result['category'] = category
            result['target_type'] = 'categorical'
            all_results['categorical'].append(result)
    
    # Test on Continuous (Lympho)
    print("\n" + "="*70)
    print("📊 PART 2: CONTINUOUS (Lympho) - 9 Methods")
    print("="*70)
    
    X_cont, y_cont, task_cont = load_full_scanb_data('continuous')
    
    for category, methods in pilot_methods.items():
        print(f"\n--- {category} Methods ---")
        for method in methods:
            result = test_method_comparison(method, X_cont, y_cont, task_cont, timeout=180)
            result['category'] = category
            result['target_type'] = 'continuous'
            all_results['continuous'].append(result)
    
    # Summary
    print("\n" + "="*70)
    print("📋 PILOT TEST SUMMARY")
    print("="*70)
    
    for target_type in ['categorical', 'continuous']:
        results = all_results[target_type]
        
        print(f"\n🎯 {target_type.upper()} ({len(results)} methods tested):")
        
        # Count successes
        std_success = sum(1 for r in results if r['standard'].get('status') == 'success')
        dask_success = sum(1 for r in results if r['dask'].get('status') == 'success')
        
        print(f"   ✅ Standard successful: {std_success}/{len(results)}")
        print(f"   ✅ Dask successful: {dask_success}/{len(results)}")
        
        # Calculate average speedup
        speedups = [r['speedup'] for r in results if r['speedup'] is not None]
        if speedups:
            avg_speedup = np.mean(speedups)
            print(f"   ⚡ Average speedup: {avg_speedup:.2f}x")
            print(f"   📊 Speedup range: {min(speedups):.2f}x to {max(speedups):.2f}x")
        
        # Top performers
        successful_std = [r for r in results if r['standard'].get('status') == 'success']
        if successful_std:
            top_method = max(successful_std, key=lambda x: x['standard'].get('cv_score', 0))
            print(f"   🏆 Best method: {top_method['method']}")
            print(f"      CV Score: {top_method['standard']['cv_score']:.4f}")
            print(f"      Features: {top_method['standard']['n_features']}")
    
    # Save results
    output_dir = Path("test_output")
    output_dir.mkdir(exist_ok=True)
    
    # Save detailed results
    all_results_flat = []
    for target_type in ['categorical', 'continuous']:
        for r in all_results[target_type]:
            flat = {
                'target_type': target_type,
                'method': r['method'],
                'category': r['category'],
                'std_time': r['standard'].get('time'),
                'std_features': r['standard'].get('n_features'),
                'std_cv_score': r['standard'].get('cv_score'),
                'std_status': r['standard'].get('status'),
                'dask_time': r['dask'].get('time'),
                'dask_features': r['dask'].get('n_features'),
                'dask_cv_score': r['dask'].get('cv_score'),
                'dask_status': r['dask'].get('status'),
                'speedup': r.get('speedup'),
            }
            all_results_flat.append(flat)
    
    results_df = pd.DataFrame(all_results_flat)
    results_df.to_csv(output_dir / "scanb_pilot_test_results.csv", index=False)
    
    print(f"\n💾 Detailed results saved to: test_output/scanb_pilot_test_results.csv")
    
    print("\n✅ Pilot test complete!")
    print("\nNext steps:")
    print("  1. Review pilot results")
    print("  2. Adjust timeouts/settings if needed")
    print("  3. Run full comprehensive test (91 experiments)")
    
    return all_results


if __name__ == "__main__":
    results = main()

