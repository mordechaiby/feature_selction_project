# SCANB Analysis Results

This directory contains comprehensive analysis and visualization outputs from the SCANB dataset comprehensive testing (Phase 3).

## 📂 Directory Contents

### Analysis Reports
- **`SCANB_ANALYSIS_REPORT.md`** - Comprehensive markdown analysis report with tables and statistics
- **`PHASE3_COMPLETION_SUMMARY.md`** - Detailed completion summary with key findings and recommendations
- **`scanb_analysis_summary.json`** - Structured data summary (machine-readable)

### Cleaned Data (for visualization/further analysis)
- **`individual_classification_clean.csv`** - Individual classification method results (25 methods)
- **`individual_regression_clean.csv`** - Individual regression method results (23 methods)
- **`combinations_categorical_clean.csv`** - Categorical combination results (20 combinations)
- **`combinations_continuous_clean.csv`** - Continuous combination results (20 combinations)

### Figures (Publication-Quality, 300 DPI)
Located in: `figures/`

1. **`accuracy_comparison.png`** (300 KB)
   - Bar charts comparing accuracy/R² across all methods
   - Side-by-side classification and regression results
   - Includes mean accuracy lines

2. **`speed_comparison.png`** (286 KB)
   - Runtime performance comparison
   - Logarithmic scale for wide range visualization
   - Identifies fastest methods

3. **`pareto_fronts.png`** (274 KB)
   - Accuracy vs Speed trade-off analysis
   - Scatter plots with feature count color-coding
   - Annotated top performers
   - Shows Pareto-optimal solutions

4. **`feature_reduction.png`** (461 KB)
   - Feature reduction ratio analysis
   - Features selected vs accuracy relationships
   - Distribution of reduction levels

5. **`method_categories.png`** (207 KB)
   - Performance comparison by method type
   - Statistical, Model-Based, Preprocessing, Dimensionality
   - Score and runtime analysis by category

6. **`combination_analysis.png`** (487 KB)
   - Method combination pipeline results
   - Runtime and reduction patterns
   - Categorical vs Continuous comparison

7. **`summary_dashboard.png`** (404 KB)
   - Comprehensive overview dashboard
   - Top performers, speed comparison, distributions
   - Summary statistics panel
   - **Best for presentations and thesis overview**

## 🔧 Scripts

### Analysis Script
**Location:** `experiments/analyze_scanb_results.py`

Analyzes all SCANB test results and generates:
- JSON summary
- Markdown report
- Cleaned CSV exports

**Run:**
```bash
python experiments/analyze_scanb_results.py
```

### Visualization Script
**Location:** `experiments/visualize_scanb_results.py`

Generates all publication-quality figures (300 DPI).

**Run:**
```bash
python experiments/visualize_scanb_results.py
```

## 📊 Key Results

### Best Individual Methods

#### Classification (PAM50):
1. **select_percentile_10** - 91.37% accuracy, 3,087 features, 0.89s
2. **select_percentile_25** - 91.14% accuracy, 7,716 features, 0.89s
3. **lasso_moderate** - 89.67% accuracy, 15,180 features, 27.03s

#### Regression (Lympho):
1. **select_percentile_25** - 0.9995 R², 7,716 features, 0.47s ⭐
2. **lasso_moderate** - 0.9995 R², 231 features, 461.58s
3. **select_percentile_10** - 0.9993 R², 3,087 features, 0.40s

### Testing Summary
- **Total experiments:** 88
- **Success rate:** 100%
- **Individual methods:** 48 (25 classification + 23 regression)
- **Combinations:** 40 (20 categorical + 20 continuous)
- **Total runtime:** ~8 hours
- **Features tested:** 30,865 gene expression features
- **Samples:** 3,069 breast cancer tumors

## 📖 How to Use These Results

### For Thesis Writing:
1. Use `SCANB_ANALYSIS_REPORT.md` for methodology and results sections
2. Include figures from `figures/` directory (all 300 DPI, thesis-ready)
3. Reference `PHASE3_COMPLETION_SUMMARY.md` for key findings
4. Use `summary_dashboard.png` for presentations

### For Further Analysis:
1. Load cleaned CSVs for custom analysis
2. Use `scanb_analysis_summary.json` for programmatic access
3. Extend `analyze_scanb_results.py` or `visualize_scanb_results.py` for custom plots

### For Method Selection:
1. Review Pareto fronts for trade-off analysis
2. Check method categories for type-specific performance
3. Use combination analysis for pipeline design

## 🎯 Recommendations

### Quick Screening:
Use **`anova_large`** (0.4s, 87-99% performance)

### Best Accuracy:
Use **`select_percentile_10`** (0.9s, 91% classification accuracy)

### Balanced Performance:
Use **`select_percentile_25`** (0.5s, 91-99.95% scores, works for both tasks)

### Maximum Reduction:
Use **`lasso_moderate`** (reduces to ~200-15k features with top performance)

## 📚 Related Documentation

- Main project README: `../../README.md`
- Comprehensive test plan: `../COMPREHENSIVE_TEST_PLAN.md`
- Developer guide: `../../docs/DEVELOPER_GUIDE.md`
- Usage guide: `../../docs/USAGE_GUIDE.md`
- Configuration guide: `../../docs/CONFIG_GUIDE.md`

## 🔗 Raw Results

Full experiment results (including detailed logs and full CSVs):
- `../scanb_results/scanb_individual_classification_1760879995/`
- `../scanb_results/scanb_individual_regression_1760895827/`
- `../scanb_results/scanb_combinations_categorical_1760903328/`
- `../scanb_results/scanb_combinations_continuous_1760909963/`

---

**Generated:** October 20, 2025  
**Phase:** 3 - SCANB Comprehensive Testing  
**Status:** ✅ Complete

