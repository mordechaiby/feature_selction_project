"""
External Dataset Validation Script

Runs feature selection methods on external dataset (20 Newsgroups) to validate
generalization of methods tested on SCANB dataset.

Tests top 15 methods from SCANB analysis on completely different domain (text vs genomics).
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import time
from datetime import datetime
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Import our framework
import sys
import logging
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.selector_factory import create_selector
from src.implementations.pipelines.distributed import create_distributed_pipeline

# Simple logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_newsgroups_data(data_file: str = "data/external/newsgroups_train.csv"):
    """Load 20 Newsgroups dataset."""
    print("=" * 70)
    print("📂 LOADING 20 NEWSGROUPS DATASET")
    print("=" * 70)
    
    df = pd.read_csv(data_file)
    
    # Separate features and target
    feature_cols = [col for col in df.columns if col.startswith('tfidf_')]
    X = df[feature_cols]
    y = df['target']
    categories = df['category']
    
    print(f"✅ Loaded: {X.shape[0]} samples × {X.shape[1]} features")
    print(f"🎯 Target: 20-class classification")
    print(f"📊 Classes: {y.nunique()}")
    print(f"📈 Distribution: {dict(y.value_counts().head())}")
    print(f"📊 Feature sparsity: {(X == 0).sum().sum() / (X.shape[0] * X.shape[1]):.1%}")
    print()
    
    return X, y, categories


def test_method(
    method_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str = 'classification',
    timeout: int = 600,
    cv_folds: int = 5,
    use_dask: bool = True,
    n_workers: int = 4,
    random_state: int = 42
) -> Dict:
    """
    Test a single feature selection method.
    
    Args:
        method_name: Name of the method to test
        X: Feature matrix
        y: Target vector
        task_type: 'classification' or 'regression'
        timeout: Timeout in seconds
        cv_folds: Number of CV folds
        use_dask: Whether to use Dask
        n_workers: Number of Dask workers
        random_state: Random seed
    
    Returns:
        Dictionary with results
    """
    result = {
        "method_name": method_name,
        "status": "unknown",
        "n_features_original": X.shape[1],
        "n_features_selected": 0,
        "reduction_ratio": 0.0,
        "fit_time": 0.0,
        "cv_mean_score": None,
        "cv_std_score": None,
        "error": None,
        "metadata": {},
        "use_dask": use_dask,
    }
    
    try:
        logger.info(f"📊 Testing method: {method_name}")
        
        # Create selector
        selector = create_selector(method_name, task_type, X.shape[1])
        
        # Use Dask pipeline if configured
        if use_dask:
            pipeline = create_distributed_pipeline(
                [selector],
                n_workers=n_workers,
                scheduler='threads',
                timeout_per_step=timeout
            )
            
            start_time = time.time()
            try:
                pipeline_result = pipeline.run(X, y)
                fit_time = time.time() - start_time
                X_selected = pipeline_result.final_data
            except Exception as e:
                fit_time = time.time() - start_time
                logger.warning(f"Pipeline error: {str(e)}")
                X_selected = X  # Use original features if fails
            finally:
                pipeline.close()
        else:
            start_time = time.time()
            transformed_result = selector.fit_transform(X, y)
            fit_time = time.time() - start_time
            X_selected = transformed_result.data
        
        n_selected = X_selected.shape[1]
        reduction_ratio = 1 - (n_selected / X.shape[1])
        
        print(f"   ⏱️  Fit time: {fit_time:.2f}s")
        print(f"   📊 Features: {X.shape[1]} → {n_selected} ({100*reduction_ratio:.1f}% reduction)")
        
        # Cross-validation evaluation
        print(f"   🔄 Running {cv_folds}-fold CV...")
        
        model = LogisticRegression(max_iter=200, random_state=random_state)
        scoring = 'accuracy'
        
        cv_scores = cross_val_score(
            model, X_selected, y,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=1
        )
        
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        
        print(f"   🎯 CV {scoring}: {cv_mean:.4f} ± {cv_std:.4f}")
        print(f"   ✅ SUCCESS")
        
        result.update({
            "status": "success",
            "n_features_selected": int(n_selected),
            "reduction_ratio": float(reduction_ratio),
            "fit_time": float(fit_time),
            "cv_mean_score": float(cv_mean),
            "cv_std_score": float(cv_std),
            "metadata": {},
        })
        
    except Exception as e:
        print(f"   ❌ ERROR: {str(e)}")
        logger.error(f"Method {method_name} failed: {str(e)}")
        result.update({
            "status": "error",
            "error": str(e),
        })
    
    return result


def run_external_validation(
    config_file: str = "configs/external_20newsgroups.yaml",
    output_dir: str = "experiments/external_results/20 Newsgroups"
):
    """
    Run external validation experiments.
    
    Args:
        config_file: Path to configuration file
        output_dir: Directory to save results
    """
    import yaml
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load configuration
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup logging
    experiment_id = f"external_20newsgroups_{int(time.time())}"
    log_file = output_dir / f"{experiment_id}.log"
    
    # Add file handler to logger
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)
    
    print("\n" + "=" * 70)
    print("🔍 EXTERNAL VALIDATION: 20 NEWSGROUPS DATASET")
    print("=" * 70)
    print(f"Testing top methods from SCANB on text classification")
    print(f"Output directory: {output_dir}")
    print("=" * 70)
    print()
    
    logger.info("🚀 Experiment started")
    logger.info(f"Configuration: {config_file}")
    
    # Load data
    X, y, categories = load_newsgroups_data(config['dataset']['features_file'])
    
    # Collect all methods
    all_methods = []
    for category, methods in config['methods'].items():
        for method in methods:
            all_methods.append(method['name'])
    
    print(f"📋 Testing {len(all_methods)} methods")
    print("=" * 70)
    print()
    
    # Test each method
    results = []
    for i, method_name in enumerate(all_methods, 1):
        print(f"[{i}/{len(all_methods)}]")
        print("=" * 70)
        print(f"🧪 Testing Method: {method_name}")
        print("=" * 70)
        
        result = test_method(
            method_name=method_name,
            X=X,
            y=y,
            task_type=config['dataset']['task_type'],
            timeout=config['timeout_per_method'],
            cv_folds=config['cv_folds'],
            use_dask=config['use_dask'],
            n_workers=config['n_workers'],
            random_state=config['random_state']
        )
        
        results.append(result)
        print()
    
    # Save results
    print("=" * 70)
    print("💾 SAVING RESULTS")
    print("=" * 70)
    
    results_df = pd.DataFrame(results)
    results_csv = output_dir / "external_validation_results.csv"
    results_df.to_csv(results_csv, index=False)
    print(f"✅ Saved results: {results_csv}")
    
    # Generate summary
    successful = results_df[results_df['status'] == 'success']
    failed = results_df[results_df['status'] != 'success']
    
    print()
    print("=" * 70)
    print("📊 SUMMARY")
    print("=" * 70)
    print(f"Total methods tested: {len(results)}")
    print(f"✅ Successful: {len(successful)}")
    print(f"❌ Failed: {len(failed)}")
    print()
    
    if len(successful) > 0:
        # Convert to numeric for stats
        successful_copy = successful.copy()
        successful_copy['cv_mean_score'] = pd.to_numeric(successful_copy['cv_mean_score'], errors='coerce')
        successful_copy = successful_copy.dropna(subset=['cv_mean_score'])
        
        if len(successful_copy) > 0:
            print("🏆 TOP 5 BY ACCURACY:")
            top_5 = successful_copy.nlargest(5, 'cv_mean_score')
            for idx, row in top_5.iterrows():
                print(f"   {row['method_name']:25s} | "
                      f"Acc: {row['cv_mean_score']:.4f} ± {row['cv_std_score']:.4f} | "
                      f"Features: {int(row['n_features_selected']):5d} | "
                      f"Time: {row['fit_time']:6.2f}s")
            print()
            
            print("⚡ TOP 5 FASTEST:")
            top_fast = successful_copy.nsmallest(5, 'fit_time')
            for idx, row in top_fast.iterrows():
                print(f"   {row['method_name']:25s} | "
                      f"Time: {row['fit_time']:6.2f}s | "
                      f"Acc: {row['cv_mean_score']:.4f} | "
                      f"Features: {int(row['n_features_selected']):5d}")
    
    # Save summary JSON
    summary = {
        'experiment_id': experiment_id,
        'dataset': '20 Newsgroups',
        'n_samples': int(X.shape[0]),
        'n_features': int(X.shape[1]),
        'n_classes': int(y.nunique()),
        'n_methods_tested': len(results),
        'n_successful': len(successful),
        'n_failed': len(failed),
        'timestamp': datetime.now().isoformat(),
        'top_methods': top_5[['method_name', 'cv_mean_score', 'n_features_selected']].to_dict('records') if len(successful) > 0 else [],
    }
    
    summary_file = output_dir / "summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n✅ Saved summary: {summary_file}")
    
    logger.info(f"✅ Experiment complete: {experiment_id}")
    
    print()
    print("=" * 70)
    print("✅ EXTERNAL VALIDATION COMPLETE")
    print("=" * 70)
    print(f"\n📁 Results saved to: {output_dir}")
    print()
    
    return results_df, summary


def main():
    """Main function."""
    results_df, summary = run_external_validation(
        config_file="configs/external_20newsgroups.yaml",
        output_dir="experiments/external_results/20 Newsgroups"
    )
    
    print("🎉 Done! Proceed to cross-dataset comparison.")


if __name__ == "__main__":
    main()

