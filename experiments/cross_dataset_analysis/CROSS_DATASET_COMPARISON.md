# Cross-Dataset Comparison Analysis

**Generated:** 2025-10-20 10:10:41

---

## Datasets Compared

| Aspect | SCANB (Genomics) | 20 Newsgroups (Text) |
|--------|------------------|----------------------|
| **Domain** | Gene expression | Text classification |
| **Samples** | 3,069 | 11,314 |
| **Features** | 30,865 | 10,000 |
| **Classes** | 5 (PAM50 subtypes) | 20 (newsgroups) |
| **Task** | Classification | Classification |

---

## Correlation Analysis

- **Spearman Correlation:** 0.797 (p=0.0006)
- **Kendall's Tau:** 0.578 (p=0.0043)
- **Methods Compared:** 14

**Interpretation:** Strong positive correlation - methods generalize well

---

## Top Generalizing Methods

These methods perform consistently well across both datasets:

1. **lasso_strict**
   - SCANB: 0.8961
   - 20 Newsgroups: 0.7302
   - Average Rank: 2.5

2. **select_percentile_25**
   - SCANB: 0.9114
   - 20 Newsgroups: 0.7025
   - Average Rank: 3.0

3. **lasso_moderate**
   - SCANB: 0.8967
   - 20 Newsgroups: 0.7295
   - Average Rank: 3.0

4. **drop_missing**
   - SCANB: 0.8882
   - 20 Newsgroups: 0.7298
   - Average Rank: 3.5

5. **select_percentile_10**
   - SCANB: 0.9137
   - 20 Newsgroups: 0.6587
   - Average Rank: 3.5

---

*Full analysis results available in JSON format and visualizations.*
