"""
Prepare 20 Newsgroups Dataset for External Validation

Downloads and prepares the 20 Newsgroups text classification dataset
for feature selection method validation. Creates high-dimensional feature
matrix using TF-IDF vectorization.

Dataset Info:
- ~18,000 documents
- 20 categories (newsgroups)
- Can create 1,000 to 50,000 features via TF-IDF
- Multi-class classification task
"""

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


def download_and_prepare_data(
    n_features: int = 10000,
    min_df: int = 5,
    max_df: float = 0.5,
    output_dir: str = "data/external"
):
    """
    Download and prepare 20 Newsgroups dataset.
    
    Args:
        n_features: Maximum number of features (TF-IDF terms)
        min_df: Minimum document frequency for terms
        max_df: Maximum document frequency ratio
        output_dir: Directory to save prepared data
    
    Returns:
        Dictionary with dataset statistics
    """
    print("=" * 70)
    print("📰 20 NEWSGROUPS DATASET PREPARATION")
    print("=" * 70)
    print()
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Download training data
    print("📥 Downloading training data...")
    newsgroups_train = fetch_20newsgroups(
        subset='train',
        remove=('headers', 'footers', 'quotes'),  # Remove metadata
        random_state=42
    )
    
    # Download test data
    print("📥 Downloading test data...")
    newsgroups_test = fetch_20newsgroups(
        subset='test',
        remove=('headers', 'footers', 'quotes'),
        random_state=42
    )
    
    print(f"✅ Downloaded {len(newsgroups_train.data)} training documents")
    print(f"✅ Downloaded {len(newsgroups_test.data)} test documents")
    print()
    
    # Get category names
    categories = newsgroups_train.target_names
    print(f"📊 Categories ({len(categories)}):")
    for i, cat in enumerate(categories):
        train_count = (newsgroups_train.target == i).sum()
        test_count = (newsgroups_test.target == i).sum()
        print(f"   {i:2d}. {cat:30s} | Train: {train_count:4d} | Test: {test_count:4d}")
    print()
    
    # Create TF-IDF features
    print(f"🔤 Creating TF-IDF features (max {n_features} features)...")
    print(f"   min_df={min_df}, max_df={max_df}")
    
    vectorizer = TfidfVectorizer(
        max_features=n_features,
        min_df=min_df,
        max_df=max_df,
        stop_words='english',
        sublinear_tf=True
    )
    
    # Fit on training data and transform both
    X_train = vectorizer.fit_transform(newsgroups_train.data)
    X_test = vectorizer.transform(newsgroups_test.data)
    
    print(f"✅ Created {X_train.shape[1]} TF-IDF features")
    print(f"   Train shape: {X_train.shape}")
    print(f"   Test shape: {X_test.shape}")
    print(f"   Sparsity: {(X_train.nnz / np.prod(X_train.shape)):.1%}")
    print()
    
    # Convert to dense and create DataFrames
    print("📊 Converting to dense format...")
    X_train_dense = X_train.toarray()
    X_test_dense = X_test.toarray()
    
    # Create feature names
    feature_names = [f"tfidf_{i:05d}" for i in range(X_train.shape[1])]
    
    # Create DataFrames
    df_train = pd.DataFrame(X_train_dense, columns=feature_names)
    df_train['target'] = newsgroups_train.target
    df_train['category'] = [categories[t] for t in newsgroups_train.target]
    
    df_test = pd.DataFrame(X_test_dense, columns=feature_names)
    df_test['target'] = newsgroups_test.target
    df_test['category'] = [categories[t] for t in newsgroups_test.target]
    
    # Combine for full dataset
    df_full = pd.concat([df_train, df_test], ignore_index=True)
    df_full['split'] = ['train'] * len(df_train) + ['test'] * len(df_test)
    
    print("✅ Created DataFrames with target and category columns")
    print()
    
    # Save data
    print("💾 Saving prepared data...")
    
    # Save full dataset
    full_path = output_dir / "newsgroups_full.csv"
    df_full.to_csv(full_path, index=False)
    print(f"   ✅ Saved full dataset: {full_path} ({full_path.stat().st_size / 1024 / 1024:.1f} MB)")
    
    # Save train split
    train_path = output_dir / "newsgroups_train.csv"
    df_train.to_csv(train_path, index=False)
    print(f"   ✅ Saved train split: {train_path} ({train_path.stat().st_size / 1024 / 1024:.1f} MB)")
    
    # Save test split
    test_path = output_dir / "newsgroups_test.csv"
    df_test.to_csv(test_path, index=False)
    print(f"   ✅ Saved test split: {test_path} ({test_path.stat().st_size / 1024 / 1024:.1f} MB)")
    
    # Save feature names (limit vocabulary for JSON size)
    vocab_path = output_dir / "newsgroups_vocabulary.json"
    with open(vocab_path, 'w') as f:
        json.dump({
            'feature_names': feature_names[:100],  # Sample of feature names
            'n_features': int(len(feature_names)),
            'n_vocabulary_terms': int(len(vectorizer.vocabulary_))
        }, f, indent=2)
    print(f"   ✅ Saved vocabulary: {vocab_path}")
    
    # Generate statistics
    stats = {
        'dataset': '20 Newsgroups',
        'preparation_date': datetime.now().isoformat(),
        'n_samples_train': int(len(df_train)),
        'n_samples_test': int(len(df_test)),
        'n_samples_total': int(len(df_full)),
        'n_features': int(X_train.shape[1]),
        'n_classes': int(len(categories)),
        'categories': list(categories),
        'class_distribution_train': {cat: int((newsgroups_train.target == i).sum()) 
                                    for i, cat in enumerate(categories)},
        'class_distribution_test': {cat: int((newsgroups_test.target == i).sum()) 
                                   for i, cat in enumerate(categories)},
        'sparsity': float(X_train.nnz / np.prod(X_train.shape)),
        'vectorizer_params': {
            'max_features': int(n_features),
            'min_df': int(min_df),
            'max_df': float(max_df),
            'stop_words': 'english',
            'sublinear_tf': True,
        },
        'data_files': {
            'full': str(full_path.name),
            'train': str(train_path.name),
            'test': str(test_path.name),
            'vocabulary': str(vocab_path.name),
        }
    }
    
    # Save statistics
    stats_path = output_dir / "newsgroups_stats.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"   ✅ Saved statistics: {stats_path}")
    print()
    
    # Print summary
    print("=" * 70)
    print("✅ DATASET PREPARATION COMPLETE")
    print("=" * 70)
    print()
    print("📊 Summary:")
    print(f"   Total samples: {stats['n_samples_total']}")
    print(f"   Train samples: {stats['n_samples_train']}")
    print(f"   Test samples: {stats['n_samples_test']}")
    print(f"   Features: {stats['n_features']}")
    print(f"   Classes: {stats['n_classes']}")
    print(f"   Sparsity: {stats['sparsity']:.1%}")
    print()
    print("📁 Files saved to: data/external/")
    print()
    
    return stats


def create_readme(output_dir: str = "data/external"):
    """Create README documentation for the dataset."""
    readme_content = """# 20 Newsgroups Dataset - External Validation

## Dataset Overview

The 20 Newsgroups dataset is a collection of approximately 18,000 newsgroup documents,
partitioned across 20 different newsgroups. It is a popular dataset for text classification
and feature selection benchmarks.

**Source:** http://qwone.com/~jason/20Newsgroups/  
**Downloaded via:** scikit-learn `fetch_20newsgroups()`

## Preparation Details

### Preprocessing
- Removed headers, footers, and quotes to focus on content
- Applied TF-IDF (Term Frequency-Inverse Document Frequency) vectorization
- Used English stop words removal
- Applied sublinear TF scaling

### Vectorization Parameters
- **max_features:** 10,000 (configurable)
- **min_df:** 5 (minimum document frequency)
- **max_df:** 0.5 (maximum document frequency ratio)
- **stop_words:** English

### Feature Engineering
Each document is represented as a vector of TF-IDF scores for terms (words/n-grams).
This creates a high-dimensional feature space suitable for feature selection validation.

## Dataset Statistics

- **Total documents:** ~18,000
- **Training set:** ~11,000 documents
- **Test set:** ~7,000 documents
- **Features:** 10,000 TF-IDF features
- **Classes:** 20 newsgroup categories
- **Sparsity:** ~1% (typical for text data)

## 20 Newsgroup Categories

1. **comp.graphics** - Computer graphics
2. **comp.os.ms-windows.misc** - Microsoft Windows
3. **comp.sys.ibm.pc.hardware** - IBM PC hardware
4. **comp.sys.mac.hardware** - Macintosh hardware
5. **comp.windows.x** - X Window System
6. **rec.autos** - Automobiles
7. **rec.motorcycles** - Motorcycles
8. **rec.sport.baseball** - Baseball
9. **rec.sport.hockey** - Hockey
10. **sci.crypt** - Cryptography
11. **sci.electronics** - Electronics
12. **sci.med** - Medicine
13. **sci.space** - Space
14. **misc.forsale** - Items for sale
15. **talk.politics.misc** - Politics
16. **talk.politics.guns** - Gun politics
17. **talk.politics.mideast** - Middle East politics
18. **talk.religion.misc** - Religion
19. **alt.atheism** - Atheism
20. **soc.religion.christian** - Christianity

## Files

### Data Files
- **newsgroups_full.csv** - Complete dataset (train + test combined)
- **newsgroups_train.csv** - Training split
- **newsgroups_test.csv** - Test split

### Metadata Files
- **newsgroups_vocabulary.json** - Feature names and vocabulary mapping
- **newsgroups_stats.json** - Detailed dataset statistics
- **README.md** - This file

### Columns
- **tfidf_XXXXX** - TF-IDF features (10,000 columns)
- **target** - Numeric class label (0-19)
- **category** - Category name (string)
- **split** - 'train' or 'test' (only in full dataset)

## Usage for Feature Selection

This dataset is ideal for validating feature selection methods because:

1. **High dimensionality** - 10,000 features provides significant reduction potential
2. **Multi-class problem** - 20 classes tests discriminative power
3. **Sparse features** - Tests methods on realistic text data
4. **Different domain** - Validates generalization from genomics to text
5. **Well-studied** - Results can be compared with literature

### Recommended Validation Protocol

1. Use 5-fold cross-validation on the training set
2. Test top methods from SCANB analysis
3. Compare method rankings across datasets
4. Analyze which methods generalize best
5. Report both accuracy and feature reduction

## Comparison with SCANB

| Aspect | SCANB | 20 Newsgroups |
|--------|-------|---------------|
| Domain | Genomics | Text |
| Samples | 3,069 | 18,000 |
| Features | 30,865 | 10,000 |
| Classes | 5 (PAM50) | 20 |
| Task | Classification | Classification |
| Sparsity | Dense | Sparse (~1%) |

## References

- Lang, K. (1995). NewsWeeder: Learning to filter netnews. In Proceedings of the 12th International Conference on Machine Learning.
- Scikit-learn documentation: https://scikit-learn.org/stable/datasets/real_world.html#newsgroups-dataset

---

**Prepared:** October 20, 2025  
**For:** M.Sc. Thesis - Feature Selection Framework Validation  
**Phase:** 4 - External Dataset Validation
"""
    
    readme_path = Path(output_dir) / "README.md"
    with open(readme_path, 'w') as f:
        f.write(readme_content)
    
    print(f"✅ Created README: {readme_path}")


def main():
    """Main preparation function."""
    print("\n" + "=" * 70)
    print("📰 20 NEWSGROUPS DATASET PREPARATION SCRIPT")
    print("=" * 70)
    print()
    
    # Prepare dataset with 10,000 features (matching SCANB scale)
    stats = download_and_prepare_data(
        n_features=10000,
        min_df=5,
        max_df=0.5,
        output_dir="data/external"
    )
    
    # Create README
    create_readme(output_dir="data/external")
    
    print("=" * 70)
    print("🎉 ALL DONE!")
    print("=" * 70)
    print()
    print("Next steps:")
    print("1. Review the prepared data in data/external/")
    print("2. Check newsgroups_stats.json for details")
    print("3. Proceed with running feature selection experiments")
    print()


if __name__ == "__main__":
    main()

