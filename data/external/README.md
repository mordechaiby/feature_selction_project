# 20 Newsgroups Dataset - External Validation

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
