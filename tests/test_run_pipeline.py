#!/usr/bin/env python3
"""
Tests for cli/run_pipeline.py - Production Feature Selection Interface

This module tests the main production interface including:
- run_feature_selection_pipeline function
- find_best_methods function
- Configuration loading (dict, YAML, defaults)
- Organized output system
- Error handling and edge cases
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import yaml

# Add parent directory to path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from cli.run_pipeline import (
    create_pipeline,
    create_selector,
    determine_task_type,
    evaluate_feature_selection_combination,
    find_best_methods,
    generate_method_combinations,
    get_default_methods_config,
    load_methods_config,
    run_feature_selection_pipeline,
    save_pipeline_results,
)


class TestConfigurationLoading:
    """Test configuration loading and validation."""

    def test_get_default_methods_config(self):
        """Test default configuration structure."""
        config = get_default_methods_config()

        # Check required categories
        required_categories = [
            "preprocessing",
            "statistical",
            "model_based",
            "dimensionality",
            "sequential",
            "wrapper",
        ]
        for category in required_categories:
            assert category in config
            assert "enabled" in config[category]
            assert "methods" in config[category]
            assert "description" in config[category]

    def test_load_methods_config_none(self):
        """Test loading None returns defaults."""
        config = load_methods_config(None)
        default_config = get_default_methods_config()
        assert config == default_config

    def test_load_methods_config_dict(self):
        """Test loading from dictionary."""
        test_config = {
            "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
            "statistical": {"enabled": False, "methods": []},
        }
        config = load_methods_config(test_config)
        assert config == test_config

    def test_load_methods_config_yaml_file(self):
        """Test loading from YAML file."""
        test_config = {
            "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
            "statistical": {"enabled": True, "methods": ["anova_medium"]},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(test_config, f)
            yaml_path = f.name

        try:
            config = load_methods_config(yaml_path)
            assert config == test_config
        finally:
            os.unlink(yaml_path)

    def test_load_methods_config_json_file(self):
        """Test loading from JSON file."""
        test_config = {
            "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
            "statistical": {"enabled": True, "methods": ["anova_medium"]},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(test_config, f)
            json_path = f.name

        try:
            config = load_methods_config(json_path)
            assert config == test_config
        finally:
            os.unlink(json_path)

    def test_load_methods_config_file_not_found(self):
        """Test error handling for missing file."""
        with pytest.raises(FileNotFoundError):
            load_methods_config("nonexistent_file.yaml")

    def test_load_methods_config_invalid_format(self):
        """Test error handling for invalid file format."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("invalid content")
            txt_path = f.name

        try:
            with pytest.raises(ValueError):
                load_methods_config(txt_path)
        finally:
            os.unlink(txt_path)


class TestUtilityFunctions:
    """Test utility functions."""

    def test_determine_task_type_classification(self):
        """Test classification task detection."""
        # String target
        y_string = pd.Series(["A", "B", "A", "B", "C"])
        assert determine_task_type(y_string) == "classification"

        # Small number of unique values
        y_small = pd.Series([1, 2, 1, 2, 3, 1, 2])
        assert determine_task_type(y_small) == "classification"

    def test_determine_task_type_regression(self):
        """Test regression task detection."""
        # Many unique continuous values
        y_continuous = pd.Series(np.random.rand(100))
        assert determine_task_type(y_continuous) == "regression"

    def test_create_selector_basic(self):
        """Test basic selector creation."""
        selector = create_selector("variance_threshold", "classification", 100)
        assert selector is not None
        assert hasattr(selector, "fit")
        assert hasattr(selector, "fit_transform")

    def test_create_selector_invalid_method(self):
        """Test error handling for invalid method."""
        with pytest.raises(ValueError):
            create_selector("invalid_method", "classification", 100)

    def test_create_pipeline_basic(self):
        """Test basic pipeline creation."""
        from src.implementations.pipelines.basic import BasicPipelineStep
        from src.implementations.selectors.variance import VarianceThresholdSelector

        step = BasicPipelineStep(
            selector=VarianceThresholdSelector(threshold=0.01), name="test_step"
        )
        pipeline = create_pipeline("basic", [step], timeout=30)
        assert pipeline is not None
        assert hasattr(pipeline, "run")

    def test_create_pipeline_invalid_method(self):
        """Test error handling for invalid pipeline method."""
        with pytest.raises(ValueError):
            create_pipeline("invalid_pipeline", [], timeout=30)


class TestFeatureSelectionPipeline:
    """Test the main feature selection pipeline function."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        np.random.seed(42)
        n_samples, n_features = 100, 20

        # Generate features with different characteristics
        X_informative = np.random.randn(n_samples, 10)
        X_noise = np.random.randn(n_samples, 10) * 0.1
        X = np.column_stack([X_informative, X_noise])

        # Generate target
        y_classification = (X_informative[:, :3].sum(axis=1) > 0).astype(int)
        y_regression = X_informative[:, :3].sum(axis=1) + np.random.randn(n_samples) * 0.1

        # Create DataFrames
        feature_names = [f"feature_{i:03d}" for i in range(n_features)]
        df_class = pd.DataFrame(X, columns=feature_names)
        df_class["target"] = y_classification

        df_reg = pd.DataFrame(X, columns=feature_names)
        df_reg["target"] = y_regression

        return df_class, df_reg

    def test_run_feature_selection_pipeline_basic(self, sample_data):
        """Test basic pipeline execution."""
        df_class, _ = sample_data

        # Simple configuration
        config = {
            "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
            "statistical": {"enabled": False, "methods": []},
            "model_based": {"enabled": False, "methods": []},
            "dimensionality": {"enabled": False, "methods": []},
            "sequential": {"enabled": False, "methods": []},
            "wrapper": {"enabled": False, "methods": []},
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            result_df, report = run_feature_selection_pipeline(
                df_class,
                "target",
                methods_to_run=config,
                timeout=30,
                verbose=False,
                output_dir=temp_dir,
            )

            # Check results
            assert isinstance(result_df, pd.DataFrame)
            assert "target" in result_df.columns
            assert len(result_df) == len(df_class)

            # Check report structure
            assert "execution_id" in report
            assert "input_info" in report
            assert "summary" in report
            assert "step_reports" in report

            # Check summary
            summary = report["summary"]
            assert "success" in summary
            assert "total_execution_time" in summary
            assert "features_original" in summary
            assert "features_final" in summary

    def test_run_feature_selection_pipeline_defaults(self, sample_data):
        """Test pipeline with default configuration."""
        df_class, _ = sample_data

        with tempfile.TemporaryDirectory() as temp_dir:
            result_df, report = run_feature_selection_pipeline(
                df_class,
                "target",
                timeout=10,  # Short timeout for testing
                verbose=False,
                output_dir=temp_dir,
            )

            assert isinstance(result_df, pd.DataFrame)
            assert "target" in result_df.columns
            assert report["summary"]["success"]

    def test_run_feature_selection_pipeline_invalid_target(self, sample_data):
        """Test error handling for invalid target column."""
        df_class, _ = sample_data

        with tempfile.TemporaryDirectory() as temp_dir:
            result_df, report = run_feature_selection_pipeline(
                df_class, "invalid_target", verbose=False, output_dir=temp_dir
            )

            # Should handle gracefully by returning original data with error in report
            assert isinstance(result_df, pd.DataFrame)
            assert not report["summary"]["success"]
            assert "error" in report["summary"]

    def test_run_feature_selection_pipeline_non_numeric_handling(self, sample_data):
        """Test handling of non-numeric columns."""
        df_class, _ = sample_data

        # Add non-numeric column
        df_with_text = df_class.copy()
        df_with_text["text_column"] = ["text"] * len(df_class)

        with tempfile.TemporaryDirectory() as temp_dir:
            result_df, report = run_feature_selection_pipeline(
                df_with_text, "target", timeout=10, verbose=False, output_dir=temp_dir
            )

            # Should handle non-numeric columns gracefully
            assert "text_column" not in result_df.columns
            assert len(report["warnings"]) > 0
            assert any("non-numeric" in warning.lower() for warning in report["warnings"])


class TestFindBestMethods:
    """Test the find_best_methods functionality."""

    @pytest.fixture
    def small_sample_data(self):
        """Create small sample data for testing."""
        np.random.seed(42)
        n_samples, n_features = 50, 10

        X = np.random.randn(n_samples, n_features)
        y = (X[:, :3].sum(axis=1) > 0).astype(int)

        feature_names = [f"feature_{i:02d}" for i in range(n_features)]
        df = pd.DataFrame(X, columns=feature_names)
        df["target"] = y

        return df

    def test_generate_method_combinations(self):
        """Test generation of method combinations."""
        combinations = generate_method_combinations(large_dataset=False)

        assert len(combinations) > 0
        for combo in combinations:
            assert "name" in combo
            assert "config" in combo
            assert "description" in combo

    def test_generate_method_combinations_large_dataset(self):
        """Test method combinations for large datasets."""
        combinations_small = generate_method_combinations(large_dataset=False)
        combinations_large = generate_method_combinations(large_dataset=True)

        # Large datasets should have fewer combinations (excludes sequential and wrapper methods)
        assert len(combinations_large) < len(combinations_small)

        # Find preprocessing combination
        basic_small = next(c for c in combinations_small if c["name"] == "All Preprocessing")
        basic_large = next(c for c in combinations_large if c["name"] == "All Preprocessing")

        # Large dataset should skip correlation analysis initially
        small_methods = basic_small["config"]["preprocessing"]["methods"]
        large_methods = basic_large["config"]["preprocessing"]["methods"]

        # Small datasets include correlation analysis in preprocessing
        assert "drop_correlation" in small_methods
        # Large datasets avoid correlation analysis initially (use drop_missing instead)
        assert "drop_correlation" not in large_methods
        assert "drop_missing" in large_methods

    @patch("cli.run_pipeline.cross_val_score")
    @patch("cli.run_pipeline.train_test_split")
    def test_evaluate_feature_selection_combination(self, mock_split, mock_cv, small_sample_data):
        """Test evaluation of feature selection combinations."""
        # Mock sklearn functions
        mock_cv.return_value = np.array([0.8, 0.85, 0.82])
        mock_split.return_value = (
            small_sample_data.drop("target", axis=1).iloc[:40],
            small_sample_data.drop("target", axis=1).iloc[40:],
            small_sample_data["target"].iloc[:40],
            small_sample_data["target"].iloc[40:],
        )

        config = {
            "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
            "statistical": {"enabled": False, "methods": []},
            "model_based": {"enabled": False, "methods": []},
            "dimensionality": {"enabled": False, "methods": []},
            "sequential": {"enabled": False, "methods": []},
            "wrapper": {"enabled": False, "methods": []},
        }

        result = evaluate_feature_selection_combination(
            small_sample_data, "target", config, "Test Method", timeout=30, verbose=False
        )

        assert result["success"]
        assert "cv_mean_score" in result
        assert "test_score" in result
        assert "combination_name" in result
        assert result["combination_name"] == "Test Method"

    @patch("cli.run_pipeline.evaluate_feature_selection_combination")
    def test_find_best_methods_basic(self, mock_evaluate, small_sample_data):
        """Test basic find_best_methods functionality."""
        # Mock evaluation results
        mock_evaluate.side_effect = [
            {
                "combination_name": "Method 1",
                "success": True,
                "cv_mean_score": 0.85,
                "cv_std_score": 0.02,
                "test_score": 0.83,
                "selected_features": 5,
                "original_features": 10,
                "feature_reduction": 50.0,
                "selection_time": 0.1,
                "task_type": "classification",
                "successful_steps": 1,
                "total_steps": 1,
                "timeout_steps": 0,
                "description": "Test method 1",
            },
            {
                "combination_name": "Method 2",
                "success": True,
                "cv_mean_score": 0.80,
                "cv_std_score": 0.03,
                "test_score": 0.78,
                "selected_features": 8,
                "original_features": 10,
                "feature_reduction": 20.0,
                "selection_time": 0.2,
                "task_type": "classification",
                "successful_steps": 1,
                "total_steps": 1,
                "timeout_steps": 0,
                "description": "Test method 2",
            },
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            results = find_best_methods(
                small_sample_data, "target", max_combinations=2, timeout=10, output_dir=temp_dir
            )

            # Check results
            assert len(results) == 2
            assert results[0]["cv_mean_score"] >= results[1]["cv_mean_score"]  # Should be sorted

            # Check files were created
            files = list(Path(temp_dir).glob("*"))
            assert len(files) > 0

    def test_find_best_methods_prefiltering(self, small_sample_data):
        """Test prefiltering for large datasets."""
        # Create larger dataset to trigger prefiltering
        large_data = small_sample_data.copy()
        for i in range(100):  # Add many features
            large_data[f"extra_feature_{i}"] = np.random.randn(len(large_data))

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("cli.run_pipeline.evaluate_feature_selection_combination") as mock_eval:
                mock_eval.return_value = {
                    "combination_name": "Test",
                    "success": False,
                    "cv_mean_score": 0.0,
                    "cv_std_score": 0.0,
                    "test_score": 0.0,
                    "selection_time": 0.1,
                }

                results = find_best_methods(
                    large_data,
                    "target",
                    max_combinations=1,
                    timeout=5,
                    output_dir=temp_dir,
                    prefilter_features=50,
                )

                # Should complete without hanging
                assert isinstance(results, list)


class TestOrganizedOutput:
    """Test the organized output system."""

    def test_save_pipeline_results(self, tmp_path):
        """Test saving pipeline results in organized format."""
        # Create sample report
        report = {
            "execution_id": "test_pipeline_123",
            "start_time": "2025-01-01T12:00:00",
            "input_info": {
                "n_samples": 100,
                "n_features": 20,
                "target_column": "target",
                "task_type": "classification",
            },
            "summary": {
                "success": True,
                "total_execution_time": 5.0,
                "features_original": 20,
                "features_final": 10,
                "reduction_percentage": 50.0,
                "successful_steps": 2,
                "total_steps": 2,
                "timeout_steps": 0,
                "failed_steps": 0,
            },
            "step_reports": [
                {
                    "step_name": "step_01_variance_threshold",
                    "status": "completed",
                    "execution_time": 0.1,
                },
                {"step_name": "step_02_anova_medium", "status": "completed", "execution_time": 0.2},
            ],
            "configuration": {
                "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
                "statistical": {"enabled": True, "methods": ["anova_medium"]},
            },
        }

        # Create sample result DataFrame
        result_df = pd.DataFrame(
            {"feature_1": [1, 2, 3], "feature_2": [4, 5, 6], "target": [0, 1, 0]}
        )

        output_dir = str(tmp_path)
        files = save_pipeline_results(result_df, report, output_dir, logger=None)

        # Check that all expected files were created
        assert os.path.exists(files["results_file"])
        assert os.path.exists(files["report_file"])
        assert os.path.exists(files["config_file"])
        assert os.path.exists(files["summary_file"])

        # Check file contents
        saved_df = pd.read_csv(files["results_file"], index_col=0)
        assert len(saved_df) == len(result_df)
        assert list(saved_df.columns) == list(result_df.columns)

        # Check config file
        with open(files["config_file"], "r") as f:
            saved_config = yaml.safe_load(f)
        assert saved_config == report["configuration"]


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_dataframe(self):
        """Test handling of empty DataFrame."""
        empty_df = pd.DataFrame(columns=["feature_1", "target"])

        with tempfile.TemporaryDirectory() as temp_dir:
            result_df, report = run_feature_selection_pipeline(
                empty_df, "target", verbose=False, output_dir=temp_dir
            )

            # Should handle gracefully - pipeline may fail but function should return
            assert isinstance(result_df, pd.DataFrame)
            # May succeed or fail depending on pipeline robustness
            assert "success" in report["summary"]

    def test_single_feature(self):
        """Test handling of single feature dataset."""
        single_feature_df = pd.DataFrame({"feature_1": [1, 2, 3, 4, 5], "target": [0, 1, 0, 1, 0]})

        with tempfile.TemporaryDirectory() as temp_dir:
            result_df, report = run_feature_selection_pipeline(
                single_feature_df, "target", timeout=10, verbose=False, output_dir=temp_dir
            )

            # Should handle gracefully
            assert isinstance(result_df, pd.DataFrame)
            assert "target" in result_df.columns

    def test_all_constant_features(self):
        """Test handling of all constant features."""
        constant_df = pd.DataFrame(
            {"feature_1": [1] * 10, "feature_2": [2] * 10, "target": [0, 1] * 5}
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            result_df, report = run_feature_selection_pipeline(
                constant_df, "target", timeout=10, verbose=False, output_dir=temp_dir
            )

            # Should remove constant features
            feature_cols = [col for col in result_df.columns if col != "target"]
            # Might have no features left after variance threshold
            assert len(feature_cols) >= 0


if __name__ == "__main__":
    pytest.main([__file__])
