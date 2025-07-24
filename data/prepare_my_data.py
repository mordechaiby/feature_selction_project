#!/usr/bin/env python3
"""
Data Preparation Script for SCANB Dataset

This script prepares the SCANB genomic data for feature selection.
It loads the main gene expression data (SCANB.csv), transposes it, 
and joins it with sample information to create datasets ready for 
feature selection with different target variables.

Usage:
    python prepare_my_data.py
"""

import sys
import os
from pathlib import Path

# Add parent directory to Python path 
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

import pandas as pd
import numpy as np

def prepare_scanb_data():
    """
    Prepare SCANB dataset for feature selection.
    
    This function:
    1. Loads the main gene expression data (SCANB.csv)
    2. Loads the sample information (sampleinfo_SCANB_t.csv)
    3. Transposes the gene expression data (genes become features)
    4. Joins the data with sample info to create ready-to-use datasets
    5. Creates separate datasets for categorical and continuous targets
    
    Returns:
        tuple: Paths to the prepared datasets (categorical, continuous)
    """
    
    print("🧬 SCANB Genomic Data Preparation")
    print("=" * 50)
    
    # =============================================================================
    # LOAD RAW DATA
    # =============================================================================
    
    print("📂 Loading SCANB gene expression data...")
    print("   This may take a moment - file is 1.6GB...")
    
    try:
        # Load the main gene expression data
        data_path = os.path.join('.', 'SCANB.csv')
        df = pd.read_csv(data_path, index_col=0)
        print(f"✅ Loaded gene expression data: {df.shape[0]} samples, {df.shape[1]} genes")
        
        # Load the sample information
        label_path = os.path.join('.', 'sampleinfo_SCANB_t.csv')
        df_label = pd.read_csv(label_path, index_col=0)
        print(f"✅ Loaded sample info: {df_label.shape[0]} samples, {df_label.shape[1]} metadata columns")
        
    except FileNotFoundError as e:
        print(f"❌ Data file not found: {e}")
        print("Expected files:")
        print("  - ./SCANB.csv (main gene expression data)")
        print("  - ./sampleinfo_SCANB_t.csv (sample metadata)")
        return None, None
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None, None
    
    # =============================================================================
    # TRANSPOSE AND JOIN DATA
    # =============================================================================
    
    print(f"\n🔧 Processing and joining data...")
    
    # Transpose the gene expression data (samples as rows, genes as columns)
    print("   📊 Transposing gene expression data...")
    df_t = df.T
    df_t.reset_index(inplace=True, names=['samplename'])
    print(f"   ✅ Transposed data: {df_t.shape[0]} samples, {df_t.shape[1]-1} genes + samplename")
    
    # Show available columns in sample info
    print(f"   📋 Available metadata columns: {list(df_label.columns)}")
    
    # =============================================================================
    # CREATE CATEGORICAL TARGET DATASET (PAM50)
    # =============================================================================
    
    print(f"\n🎯 Creating categorical dataset (PAM50 subtype)...")
    
    # Join with PAM50 (categorical target)
    categorical_df = pd.merge(df_t, df_label[['samplename', 'PAM50']], on='samplename', how='inner')
    categorical_df = categorical_df.set_index('samplename', drop=True).rename_axis(None)
    
    # Remove samples with missing PAM50 labels
    initial_samples = len(categorical_df)
    categorical_df = categorical_df.dropna(subset=['PAM50'])
    final_samples = len(categorical_df)
    
    print(f"   📊 Samples with PAM50 labels: {final_samples}/{initial_samples}")
    print(f"   🏷️  PAM50 classes: {sorted(categorical_df['PAM50'].unique())}")
    print(f"   📈 Class distribution:")
    for class_name, count in categorical_df['PAM50'].value_counts().items():
        print(f"      {class_name}: {count} samples")
    
    # =============================================================================
    # CREATE CONTINUOUS TARGET DATASET (Lympho)
    # =============================================================================
    
    print(f"\n🎯 Creating continuous dataset (Lympho infiltration)...")
    
    # Join with Lympho (continuous target)
    continuous_df = pd.merge(df_t, df_label[['samplename', 'Lympho']], on='samplename', how='inner')
    continuous_df = continuous_df.set_index('samplename', drop=True).rename_axis(None)
    
    # Remove samples with missing Lympho values
    initial_samples = len(continuous_df)
    continuous_df = continuous_df.dropna(subset=['Lympho'])
    final_samples = len(continuous_df)
    
    print(f"   📊 Samples with Lympho values: {final_samples}/{initial_samples}")
    print(f"   📈 Lympho range: {continuous_df['Lympho'].min():.3f} to {continuous_df['Lympho'].max():.3f}")
    print(f"   📊 Lympho mean: {continuous_df['Lympho'].mean():.3f} ± {continuous_df['Lympho'].std():.3f}")
    
    # =============================================================================
    # SAVE PREPARED DATASETS
    # =============================================================================
    
    # Create output directory
    output_dir = Path("prepared_data")
    output_dir.mkdir(exist_ok=True)
    
    # Save categorical dataset
    categorical_file = output_dir / "scanb_categorical.csv"
    categorical_df.to_csv(categorical_file, index=True)
    print(f"\n💾 Saved categorical dataset: {categorical_file}")
    print(f"   📊 Shape: {categorical_df.shape[0]} samples × {categorical_df.shape[1]-1} genes + PAM50 target")
    
    # Save continuous dataset  
    continuous_file = output_dir / "scanb_continuous.csv"
    continuous_df.to_csv(continuous_file, index=True)
    print(f"💾 Saved continuous dataset: {continuous_file}")
    print(f"   📊 Shape: {continuous_df.shape[0]} samples × {continuous_df.shape[1]-1} genes + Lympho target")
    
    return str(categorical_file), str(continuous_file)


def create_usage_examples(categorical_file, continuous_file):
    """Create usage examples for both prepared datasets."""
    
    print(f"\n📚 USAGE EXAMPLES:")
    print("=" * 50)
    
    print(f"🔹 For CLASSIFICATION (PAM50 molecular subtypes):")
    print(f"   python run_feature_selection_universal.py {categorical_file} PAM50")
    print()
    
    print(f"🔹 For REGRESSION (Lymphocyte infiltration score):")
    print(f"   python run_feature_selection_universal.py {continuous_file} Lympho")
    print()
    
    print(f"🔹 Command line usage:")
    print(f"   python run_feature_selection_universal.py DATASET_FILE TARGET_COLUMN")
    print()
    
    print(f"💡 DATASETS CREATED:")
    print(f"   📁 {categorical_file} - For classification tasks (PAM50 subtypes)")
    print(f"   📁 {continuous_file} - For regression tasks (Lympho infiltration)")
    print()
    
    print(f"🎯 TARGET VARIABLES:")
    print(f"   • PAM50: Categorical (5 breast cancer molecular subtypes)")
    print(f"   • Lympho: Continuous (lymphocyte infiltration score)")


def main():
    """Main function to prepare SCANB data."""
    
    print("🚀 SCANB Genomic Data Preparation for Feature Selection")
    print("=" * 70)
    print("This script prepares the SCANB genomic dataset for feature selection.")
    print("It creates two datasets: one for classification and one for regression.")
    print()
    
    # Prepare the data
    categorical_file, continuous_file = prepare_scanb_data()
    
    if categorical_file and continuous_file:
        # Create usage examples
        create_usage_examples(categorical_file, continuous_file)
        
        print(f"\n✨ Data preparation complete!")
        print(f"📁 Prepared datasets saved in: prepared_data/")
        print(f"🚀 Ready for feature selection!")
        
    else:
        print(f"\n❌ Data preparation failed!")
        print(f"Please check your data files and try again.")


if __name__ == "__main__":
    main() 