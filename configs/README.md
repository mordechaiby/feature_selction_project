# Configuration Files

This folder contains YAML configuration files for running experiments with the feature selection framework.

## Files

### General Configuration Files

#### `demo_experiment.yaml`
A demonstration experiment configuration showing how to set up feature selection experiments with various selectors and models.

#### `experiment_template.yaml` 
A template configuration file that can be copied and modified to create new experiment configurations. Contains examples of all supported configuration options including Phase 1 & 2 additions.

#### `sample_config.yaml`
Sample configuration file with common use cases and method combinations.

### SCANB Experiment Configurations (Phase 3)

#### `scanb_categorical_individual.yaml`
Configuration for testing individual methods on SCANB PAM50 (categorical target).
- Tests 26 individual methods
- 5-fold cross-validation
- Pre-filters to 2000 most variable features
- 300-second timeout per method

#### `scanb_continuous_individual.yaml`
Configuration for testing individual methods on SCANB Lympho (continuous target).
- Tests 25 individual methods (excludes chi-square)
- Regression task configuration
- Same structure as categorical config

#### `scanb_combinations.yaml`
Configuration for testing 20 predefined "best" method combinations.
- Covers preprocessing-only, statistical-only, model-based, and hybrid approaches
- Tests combinations on both categorical and continuous targets
- Includes new Phase 1 methods (ensemble, statistical, optimization)

## Usage

These configuration files are used by the experiment runners in the `experiments/` folder. They define:

- Feature selection algorithms to use
- Model configurations
- Data preprocessing steps  
- Experiment parameters and settings
- Output formats and logging options

## Configuration Format

All configuration files use YAML format with structured sections for different experiment components. See the template file for detailed examples of all available options. 