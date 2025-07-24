"""
Quick test to verify timeout mechanism works correctly.

Tests with 5-second timeout on full SCANB dataset.
"""

import sys
from pathlib import Path

parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

import signal
import time
from contextlib import contextmanager

import pandas as pd
from src.utils import create_selector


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


def test_with_timeout(method_name, X, y, task_type, timeout=5):
    """Test a method with timeout."""
    print(f"\n🧪 Testing {method_name} with {timeout}s timeout:")
    
    try:
        with time_limit(timeout):
            selector = create_selector(method_name, task_type, X.shape[1])
            
            start = time.time()
            result = selector.fit_transform(X, y)
            elapsed = time.time() - start
            
            print(f"   ✅ Completed in {elapsed:.2f}s")
            print(f"   📊 Features: {X.shape[1]} → {result.data.shape[1]}")
            return 'success', elapsed
            
    except TimeoutException:
        print(f"   ⏰ TIMEOUT (as expected for slow methods)")
        return 'timeout', timeout
    except Exception as e:
        print(f"   ❌ Error: {str(e)[:80]}")
        return 'error', 0


def main():
    """Main test."""
    print("="*70)
    print("⏰ TIMEOUT MECHANISM TEST (5-second timeout)")
    print("="*70)
    
    # Load full dataset
    print("\n📂 Loading full SCANB dataset...")
    df = pd.read_csv('data/prepared_data/scanb_categorical.csv', index_col=0)
    X = df.drop('PAM50', axis=1)
    y = df['PAM50']
    
    # Make non-negative
    X = X - X.min().min() + 0.01
    
    print(f"   ✅ Loaded: {X.shape[0]} samples × {X.shape[1]} features")
    print(f"   🎯 Testing with 5-second timeout on FULL dataset")
    
    # Test fast method (should complete)
    fast_method = 'variance_threshold'
    status1, time1 = test_with_timeout(fast_method, X, y, 'classification', timeout=5)
    
    # Test slow method (should timeout)
    slow_method = 'drop_correlation'  # Correlation on 30K features will timeout
    status2, time2 = test_with_timeout(slow_method, X, y, 'classification', timeout=5)
    
    # Summary
    print(f"\n{'='*70}")
    print("📋 SUMMARY:")
    print(f"{'='*70}")
    print(f"   {fast_method}: {status1} ({time1:.2f}s)")
    print(f"   {slow_method}: {status2} ({time2:.2f}s)")
    
    if status1 == 'success' and status2 == 'timeout':
        print(f"\n✅ Timeout mechanism working correctly!")
        print(f"   • Fast methods complete within timeout")
        print(f"   • Slow methods properly timeout")
        return 0
    else:
        print(f"\n⚠️  Unexpected results - check timeout implementation")
        return 1


if __name__ == "__main__":
    exit(main())

