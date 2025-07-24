"""
Test all new Phase 1 selectors with real SCANB data.

This script validates that all newly implemented selectors work correctly
with real genomic data.
"""

import sys
from pathlib import Path

# Add parent directory to path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

import signal
import time
from contextlib import contextmanager
from typing import Any, Dict

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression

from src.implementations.selectors import (
    # Ensemble selectors (Phase 1.1)
    VotingSelector,
    UnionSelector,
    IntersectionSelector,
    StackingSelector,
    # Statistical selectors (Phase 1.2)
    ChiSquareSelector,
    InformationGainSelector,
    ReliefFSelector,
    # Optimization selectors (Phase 1.3)
    SimulatedAnnealingSelector,
    GreedySelector,
    # Base selectors for ensemble
    ANOVASelector,
    MutualInfoSelector,
    LassoSelector,
)


class TimeoutException(Exception):
    """Raised when a selector takes too long."""
    pass


@contextmanager
def time_limit(seconds: int):
    """Context manager to limit execution time."""
    def signal_handler(signum, frame):
        raise TimeoutException(f"Execution exceeded {seconds} seconds")
    
    # Set the signal handler
    old_handler = signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    
    try:
        yield
    finally:
        signal.alarm(0)  # Disable the alarm
        signal.signal(signal.SIGALRM, old_handler)


def load_scanb_data(sample_size: int = 500, max_features: int = 1000):
    """
    Load SCANB data for testing.
    
    Args:
        sample_size: Number of samples to use
        max_features: Maximum number of features to keep
    
    Returns:
        X, y: Feature matrix and target vector
    """
    print("📂 Loading SCANB categorical data...")
    
    try:
        df = pd.read_csv('data/prepared_data/scanb_categorical.csv', index_col=0)
        print(f"   ✅ Loaded: {df.shape[0]} samples × {df.shape[1]-1} features")
        
        # Sample data for faster testing
        if sample_size < len(df):
            df = df.sample(n=sample_size, random_state=42)
            print(f"   📊 Sampled to {sample_size} samples")
        
        # Separate features and target
        X = df.drop('PAM50', axis=1)
        y = df['PAM50']
        
        # Reduce features for testing if needed
        if max_features < X.shape[1]:
            # Select most variable features
            variances = X.var()
            top_features = variances.nlargest(max_features).index
            X = X[top_features]
            print(f"   📉 Reduced to {max_features} most variable features")
        
        # Make features non-negative for chi-square (add minimum + small constant)
        X_min = X.min().min()
        if X_min < 0:
            X = X - X_min + 0.01
            print(f"   🔧 Made features non-negative for chi-square test")
        
        print(f"   📊 Final data: {X.shape[0]} samples × {X.shape[1]} features")
        print(f"   🎯 Target classes: {y.unique()}")
        
        return X, y
        
    except FileNotFoundError:
        print("   ❌ SCANB data not found. Using synthetic data instead.")
        from sklearn.datasets import make_classification
        X, y = make_classification(
            n_samples=sample_size,
            n_features=min(max_features, 100),
            n_informative=30,
            n_redundant=10,
            random_state=42
        )
        X = pd.DataFrame(X, columns=[f"gene_{i}" for i in range(X.shape[1])])
        y = pd.Series(y, name="PAM50")
        
        # Make non-negative
        X = X - X.min().min() + 0.01
        
        return X, y


def test_selector(
    name: str,
    selector: Any,
    X: pd.DataFrame,
    y: pd.Series,
    timeout: int = 300
) -> Dict[str, Any]:
    """
    Test a single selector with timeout protection.
    
    Args:
        name: Name of the selector
        selector: Selector instance
        X: Feature matrix
        y: Target vector
        timeout: Maximum seconds allowed
    
    Returns:
        Dictionary with test results
    """
    result = {
        "name": name,
        "status": "unknown",
        "n_features_selected": 0,
        "execution_time": 0.0,
        "cv_score": None,
        "error": None,
    }
    
    print(f"\n{'='*70}")
    print(f"🧪 Testing: {name}")
    print(f"{'='*70}")
    
    try:
        with time_limit(timeout):
            # Fit and transform
            start_time = time.time()
            transformed_result = selector.fit_transform(X, y)
            fit_time = time.time() - start_time
            
            # Get selected features
            X_selected = transformed_result.data
            n_selected = X_selected.shape[1]
            
            # Evaluate with quick CV
            print(f"   ⏱️  Fit time: {fit_time:.2f}s")
            print(f"   📊 Features: {X.shape[1]} → {n_selected} ({100 * (1 - n_selected/X.shape[1]):.1f}% reduction)")
            
            # Quick CV evaluation
            model = LogisticRegression(max_iter=100, random_state=42)
            cv_scores = cross_val_score(model, X_selected, y, cv=3, n_jobs=1)
            cv_score = cv_scores.mean()
            
            print(f"   🎯 CV Accuracy: {cv_score:.4f} ± {cv_scores.std():.4f}")
            print(f"   ✅ SUCCESS")
            
            result.update({
                "status": "success",
                "n_features_selected": n_selected,
                "execution_time": fit_time,
                "cv_score": cv_score,
                "metadata": transformed_result.metadata,
            })
            
    except TimeoutException as e:
        result.update({
            "status": "timeout",
            "error": str(e),
        })
        print(f"   ⏰ TIMEOUT: Exceeded {timeout} seconds")
        
    except Exception as e:
        result.update({
            "status": "error",
            "error": str(e),
        })
        print(f"   ❌ ERROR: {str(e)}")
    
    return result


def main():
    """Main test function."""
    print("="*70)
    print("🧬 TESTING NEW PHASE 1 SELECTORS WITH REAL SCANB DATA")
    print("="*70)
    
    # Load data
    X, y = load_scanb_data(sample_size=500, max_features=500)
    
    # Define all new selectors to test
    selectors_to_test = []
    
    # ========== PHASE 1.2: STATISTICAL SELECTORS ==========
    print("\n" + "="*70)
    print("📊 PHASE 1.2: STATISTICAL SELECTORS")
    print("="*70)
    
    selectors_to_test.extend([
        ("ChiSquare (k=20)", ChiSquareSelector(k=20)),
        ("ChiSquare (k=50)", ChiSquareSelector(k=50)),
        ("InformationGain (k=20)", InformationGainSelector(k=20, mode="classification", random_state=42)),
        ("InformationGain (k=50)", InformationGainSelector(k=50, mode="classification", random_state=42)),
        ("ReliefF (k=20)", ReliefFSelector(k=20, n_neighbors=10, n_samples=300, random_state=42)),
        ("ReliefF (k=50)", ReliefFSelector(k=50, n_neighbors=10, n_samples=300, random_state=42)),
    ])
    
    # Test statistical selectors
    statistical_results = []
    for name, selector in selectors_to_test[-6:]:
        result = test_selector(name, selector, X, y, timeout=300)
        statistical_results.append(result)
    
    # ========== PHASE 1.3: OPTIMIZATION SELECTORS ==========
    print("\n" + "="*70)
    print("🔍 PHASE 1.3: OPTIMIZATION SELECTORS")
    print("="*70)
    
    optimization_selectors = [
        ("SimulatedAnnealing (k=15)", SimulatedAnnealingSelector(
            n_features_to_select=15,
            max_iterations=30,
            cv=3,
            random_state=42
        )),
        ("SimulatedAnnealing (k=25)", SimulatedAnnealingSelector(
            n_features_to_select=25,
            max_iterations=50,
            cv=3,
            random_state=42
        )),
        ("Greedy (k=15)", GreedySelector(
            n_features_to_select=15,
            min_improvement=0.001,
            cv=3,
            random_state=42
        )),
        ("Greedy (k=25)", GreedySelector(
            n_features_to_select=25,
            min_improvement=0.001,
            cv=3,
            random_state=42
        )),
    ]
    
    optimization_results = []
    for name, selector in optimization_selectors:
        result = test_selector(name, selector, X, y, timeout=300)
        optimization_results.append(result)
    
    # ========== PHASE 1.1: ENSEMBLE SELECTORS ==========
    print("\n" + "="*70)
    print("🎯 PHASE 1.1: ENSEMBLE SELECTORS")
    print("="*70)
    
    # Create base selectors for ensemble
    anova = ANOVASelector(k=50, mode="classification")
    mutual_info = MutualInfoSelector(k=50, mode="classification", random_state=42)
    lasso = LassoSelector(alpha=0.05, mode="classification", random_state=42)
    
    ensemble_selectors = [
        ("Voting (ANOVA + MutualInfo)", VotingSelector(
            [anova, mutual_info],
            voting_threshold=0.5
        )),
        ("Union (ANOVA + MutualInfo)", UnionSelector(
            [ANOVASelector(k=30, mode="classification"),
             MutualInfoSelector(k=30, mode="classification", random_state=42)]
        )),
        ("Intersection (ANOVA + MutualInfo)", IntersectionSelector(
            [ANOVASelector(k=60, mode="classification"),
             MutualInfoSelector(k=60, mode="classification", random_state=42)]
        )),
        ("Stacking (ANOVA+MI → Lasso)", StackingSelector(
            [ANOVASelector(k=100, mode="classification"),
             MutualInfoSelector(k=100, mode="classification", random_state=42)],
            LassoSelector(alpha=0.1, mode="classification", random_state=42)
        )),
    ]
    
    ensemble_results = []
    for name, selector in ensemble_selectors:
        result = test_selector(name, selector, X, y, timeout=300)
        ensemble_results.append(result)
    
    # ========== SUMMARY ==========
    print("\n" + "="*70)
    print("📋 SUMMARY OF ALL TESTS")
    print("="*70)
    
    all_results = statistical_results + optimization_results + ensemble_results
    
    successful = [r for r in all_results if r["status"] == "success"]
    timeouts = [r for r in all_results if r["status"] == "timeout"]
    errors = [r for r in all_results if r["status"] == "error"]
    
    print(f"\n✅ Successful: {len(successful)}/{len(all_results)}")
    print(f"⏰ Timeouts: {len(timeouts)}/{len(all_results)}")
    print(f"❌ Errors: {len(errors)}/{len(all_results)}")
    
    if successful:
        print(f"\n🏆 TOP 5 PERFORMERS BY CV ACCURACY:")
        successful_sorted = sorted(successful, key=lambda x: x["cv_score"], reverse=True)
        for i, r in enumerate(successful_sorted[:5], 1):
            print(f"   {i}. {r['name']}")
            print(f"      📊 Features: {r['n_features_selected']}")
            print(f"      🎯 CV Score: {r['cv_score']:.4f}")
            print(f"      ⏱️  Time: {r['execution_time']:.2f}s")
    
    if successful:
        print(f"\n⚡ TOP 5 FASTEST METHODS:")
        fastest = sorted(successful, key=lambda x: x["execution_time"])
        for i, r in enumerate(fastest[:5], 1):
            print(f"   {i}. {r['name']}")
            print(f"      ⏱️  Time: {r['execution_time']:.2f}s")
            print(f"      🎯 CV Score: {r['cv_score']:.4f}")
    
    if timeouts:
        print(f"\n⏰ TIMED OUT METHODS:")
        for r in timeouts:
            print(f"   - {r['name']}")
    
    if errors:
        print(f"\n❌ FAILED METHODS:")
        for r in errors:
            print(f"   - {r['name']}: {r['error']}")
    
    # Save results to file
    results_df = pd.DataFrame([
        {
            "selector": r["name"],
            "status": r["status"],
            "n_features": r["n_features_selected"],
            "execution_time": r["execution_time"],
            "cv_score": r["cv_score"],
            "error": r["error"]
        }
        for r in all_results
    ])
    
    output_file = "test_output/phase1_real_data_validation.csv"
    results_df.to_csv(output_file, index=False)
    print(f"\n💾 Results saved to: {output_file}")
    
    return all_results


if __name__ == "__main__":
    results = main()
    
    # Exit with error code if any failures
    failures = [r for r in results if r["status"] != "success"]
    if failures:
        print(f"\n⚠️  {len(failures)} selector(s) did not complete successfully")
        exit(1)
    else:
        print(f"\n🎉 All {len(results)} selectors completed successfully!")
        exit(0)

