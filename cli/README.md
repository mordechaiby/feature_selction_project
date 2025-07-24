# CLI Directory

This folder contains the command-line interface (CLI) tools for running feature selection on your data.

## 📁 Files

### `run_pipeline.py`
**Main production interface** for feature selection:
- Flexible configuration (dict, YAML, or intelligent defaults)
- Organized output with execution-specific folders
- Comprehensive reporting and logging
- Built-in best method finder
- Timeout protection and error handling
- Support for all pipeline types (basic, parallel, conditional, composite)

### `run_pipeline_from_code.py`
Python API usage examples showing how to use `run_pipeline.py` functions directly from your code.

### `QUICK_START.md`
Quick start guide showing how to run feature selection in 2 simple steps.

## 🚀 Quick Usage

```bash
# Basic feature selection
python cli/run_pipeline.py --data your_data.csv --target target_column

# Find best methods for your dataset
python cli/run_pipeline.py --find-best --data your_data.csv --target target_column

# Use custom configuration
python cli/run_pipeline.py --data your_data.csv --target target_column --config configs/your_config.yaml

# Run demonstration
python cli/run_pipeline.py --demo
```

## 📚 For More Information

See:
- `../run_pipeline_from_code.py` - Python API usage examples
- `../docs/` - Complete documentation
- `../USAGE_GUIDE.md` - Detailed programmatic usage guide

## 🗂️ Data Preparation

For SCANB genomic data preparation, use:
- `../data/prepare_my_data.py` - Prepares SCANB datasets for feature selection 