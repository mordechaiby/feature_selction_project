# Data Directory

This directory contains sample datasets and data processing utilities for the feature selection framework.

## Files

### Sample Datasets
- `SCANB.csv` - SCANB breast cancer genomic dataset (gene expression data, 1.6GB)
- `sampleinfo_SCANB_t.csv` - Sample metadata and clinical information (139KB)

### Data Preparation
- `prepare_my_data.py` - Data preparation script for SCANB genomic data
- `prepared_data/` - Output directory for prepared datasets

## Usage

To prepare SCANB data for feature selection:

```bash
cd data
python prepare_my_data.py
```

This will create:
- `prepared_data/scanb_categorical.csv` - For classification tasks (PAM50 molecular subtypes)
- `prepared_data/scanb_continuous.csv` - For regression tasks (Lymphocyte infiltration scores)

## Data Format

All prepared datasets follow the convention:
- **Rows** = samples (patients)
- **Columns** = features (genes) + target column
- **Index** = sample identifiers
- **Target column** clearly named (e.g., 'PAM50', 'Lympho')

This format is ready for use with `../cli/run_pipeline.py`.

## Dataset Details

- **SCANB Dataset**: 3,069 breast cancer samples × 30,865 genes
- **PAM50 Target**: 5 molecular subtypes (Basal, Her2, LumA, LumB, Normal)
- **Lympho Target**: Continuous lymphocyte infiltration scores (0.0 to 1.0)

## Adding New Datasets

When adding new datasets:
1. Use CSV format with samples as rows, features as columns
2. Ensure proper column headers and index
3. Document the dataset purpose and source
4. Update relevant configurations if needed 