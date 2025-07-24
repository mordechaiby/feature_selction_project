"""
Dask utilities for distributed feature selection.

This module provides utilities to help feature selectors work with
Dask DataFrames for improved performance on large datasets.
"""

from typing import Optional, Union

import dask.dataframe as dd
import numpy as np
import pandas as pd


def ensure_pandas(df: Union[pd.DataFrame, dd.DataFrame]) -> pd.DataFrame:
    """
    Ensure input is a pandas DataFrame.
    
    Args:
        df: Pandas or Dask DataFrame
    
    Returns:
        Pandas DataFrame
    """
    if isinstance(df, dd.DataFrame):
        return df.compute()
    return df


def ensure_dask(df: pd.DataFrame, npartitions: Optional[int] = None) -> dd.DataFrame:
    """
    Ensure input is a Dask DataFrame.
    
    Args:
        df: Pandas DataFrame
        npartitions: Number of partitions (auto-calculated if None)
    
    Returns:
        Dask DataFrame
    """
    if isinstance(df, dd.DataFrame):
        return df
    
    if npartitions is None:
        # Heuristic: 1 partition per 10k rows, minimum 2
        npartitions = max(2, len(df) // 10000)
    
    return dd.from_pandas(df, npartitions=npartitions)


def compute_correlation_dask(
    df: Union[pd.DataFrame, dd.DataFrame],
    method: str = 'pearson',
    chunk_size: Optional[int] = None
) -> pd.DataFrame:
    """
    Compute correlation matrix using Dask for memory efficiency.
    
    Args:
        df: Input DataFrame (pandas or Dask)
        method: Correlation method ('pearson', 'spearman', 'kendall')
        chunk_size: Size of chunks for computation
    
    Returns:
        Correlation matrix as pandas DataFrame
    """
    # Convert to Dask if needed
    if isinstance(df, pd.DataFrame):
        ddf = ensure_dask(df)
    else:
        ddf = df
    
    # Compute correlation using Dask
    if method == 'pearson':
        corr_matrix = ddf.corr(method='pearson').compute()
    else:
        # For non-pearson methods, fall back to pandas
        # (Dask doesn't support all correlation methods efficiently)
        pdf = ensure_pandas(ddf)
        corr_matrix = pdf.corr(method=method)
    
    return corr_matrix


def compute_variance_dask(
    df: Union[pd.DataFrame, dd.DataFrame],
    sample_size: Optional[int] = None
) -> pd.Series:
    """
    Compute feature variances using Dask.
    
    Args:
        df: Input DataFrame
        sample_size: Sample size for variance calculation (None = use all)
    
    Returns:
        Series of variances for each feature
    """
    # Convert to Dask if needed
    if isinstance(df, pd.DataFrame):
        ddf = ensure_dask(df)
    else:
        ddf = df
    
    # Sample if requested
    if sample_size and sample_size < len(df):
        ddf = ddf.sample(frac=sample_size/len(df), random_state=42)
    
    # Compute variance
    variances = ddf.var().compute()
    
    return variances


def compute_missing_ratio_dask(
    df: Union[pd.DataFrame, dd.DataFrame]
) -> pd.Series:
    """
    Compute missing value ratios using Dask.
    
    Args:
        df: Input DataFrame
    
    Returns:
        Series of missing ratios for each feature
    """
    if isinstance(df, pd.DataFrame):
        ddf = ensure_dask(df)
    else:
        ddf = df
    
    # Compute missing ratios
    n_rows = len(ddf)
    missing_counts = ddf.isnull().sum().compute()
    missing_ratios = missing_counts / n_rows
    
    return missing_ratios


def chunked_correlation_matrix(
    df: pd.DataFrame,
    chunk_size: int = 100,
    method: str = 'pearson'
) -> pd.DataFrame:
    """
    Compute correlation matrix in chunks to save memory.
    
    This is useful when Dask DataFrame conversion is not desirable
    but memory efficiency is needed.
    
    Args:
        df: Input DataFrame
        chunk_size: Number of features to process at once
        method: Correlation method
    
    Returns:
        Full correlation matrix
    """
    n_features = df.shape[1]
    feature_names = df.columns
    
    # Initialize correlation matrix
    corr_matrix = np.eye(n_features)
    
    # Compute in chunks
    for i in range(0, n_features, chunk_size):
        end_i = min(i + chunk_size, n_features)
        chunk_i = df.iloc[:, i:end_i]
        
        for j in range(i, n_features, chunk_size):
            end_j = min(j + chunk_size, n_features)
            chunk_j = df.iloc[:, j:end_j]
            
            # Compute correlation between all pairs in these chunks
            chunk_corr = chunk_i.corrwith(chunk_j, method=method)
            
            # For same chunk (i==j), compute full correlation matrix
            if i == j:
                sub_corr = chunk_i.corr(method=method)
                corr_matrix[i:end_i, j:end_j] = sub_corr.values
            else:
                # For different chunks, use corrwith and expand
                for local_i, global_i in enumerate(range(i, end_i)):
                    for local_j, global_j in enumerate(range(j, end_j)):
                        if global_i < len(chunk_i.columns) and global_j < len(chunk_j.columns):
                            corr_matrix[global_i, global_j] = chunk_i.iloc[:, local_i].corr(
                                chunk_j.iloc[:, local_j], method=method
                            )
                            corr_matrix[global_j, global_i] = corr_matrix[global_i, global_j]
    
    return pd.DataFrame(corr_matrix, index=feature_names, columns=feature_names)


def parallel_apply_dask(
    df: Union[pd.DataFrame, dd.DataFrame],
    func: callable,
    n_workers: Optional[int] = None
):
    """
    Apply a function to DataFrame in parallel using Dask.
    
    Args:
        df: Input DataFrame
        func: Function to apply
        n_workers: Number of workers
    
    Returns:
        Result of applying function
    """
    ddf = ensure_dask(df)
    
    # Apply function using Dask map_partitions
    result = ddf.map_partitions(func).compute()
    
    return result

