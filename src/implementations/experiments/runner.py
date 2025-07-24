"""
Experiment runner implementations for the feature selection system.

This module provides concrete implementations of experiment runners
that can execute experiments sequentially or concurrently.
"""

import logging
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.interfaces.base import BaseExperiment
from src.interfaces.experiment import (
    ExperimentConfig,
    ExperimentResult,
    ExperimentRunner,
    ExperimentStatus,
)
from src.interfaces.pipeline import PipelineResult
from src.utils import MemoryMonitor, Timer, setup_experiment_logging


class BasicExperiment(BaseExperiment):
    """
    Basic experiment implementation.
    
    This experiment runs a pipeline on data and collects results.
    """
    
    def __init__(self, name: str, pipeline, model=None, config: Optional[ExperimentConfig] = None):
        super().__init__(name)
        
        # Handle different pipeline input types
        if hasattr(pipeline, 'run'):
            # Already a pipeline object
            self.pipeline = pipeline
        else:
            # Assume it's a list of selectors, wrap in BasicPipeline
            from src.implementations.pipelines.basic import BasicPipeline, BasicPipelineStep
            
            if isinstance(pipeline, list):
                # List of selectors - wrap each in BasicPipelineStep
                steps = []
                for i, selector in enumerate(pipeline):
                    if hasattr(selector, 'fit_transform'):
                        step = BasicPipelineStep(selector, name=f"step_{i}_{selector.__class__.__name__}")
                        steps.append(step)
                    else:
                        # Already a step
                        steps.append(selector)
                self.pipeline = BasicPipeline(steps)
            else:
                # Single selector
                if hasattr(pipeline, 'fit_transform'):
                    step = BasicPipelineStep(pipeline, name=f"step_{pipeline.__class__.__name__}")
                    self.pipeline = BasicPipeline([step])
                else:
                    # Assume it's already a step or pipeline
                    self.pipeline = pipeline
        
        self.model = model
        self.config = config or ExperimentConfig(
            name=name,
            description=f"Basic experiment: {name}",
            pipeline_config={},
            model_config={},
            evaluation_config={}
        )
        self.logger = logging.getLogger(__name__)
    
    def run(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Run the experiment.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            Dictionary with experiment results
        """
        start_time = time.time()
        
        try:
            # Run pipeline
            pipeline_result = self.pipeline.run(X, y)
            
            if not pipeline_result.success:
                raise Exception(f"Pipeline failed: {pipeline_result.error}")
            
            # Train model if provided
            model_metrics = {}
            if self.model:
                # Use selected features
                selected_features = pipeline_result.final_data
                
                # Split data for evaluation (simple train/test split)
                from sklearn.model_selection import train_test_split
                X_train, X_test, y_train, y_test = train_test_split(
                    selected_features, y, test_size=0.2, random_state=42
                )
                
                # Train model
                self.model.fit(X_train, y_train)
                
                # Evaluate model
                model_metrics = self.model.evaluate(X_test, y_test)
            
            # Collect results
            execution_time = time.time() - start_time
            
            results = {
                'experiment_name': self.name,
                'pipeline_result': pipeline_result,
                'model_metrics': model_metrics,
                'execution_time': execution_time,
                'input_shape': X.shape,
                'output_shape': pipeline_result.final_data.shape,
                'feature_reduction': (X.shape[1] - pipeline_result.final_data.shape[1]) / X.shape[1],
                'success': True,
                'error': None
            }
            
            self.results_ = results
            return results
            
        except Exception as e:
            execution_time = time.time() - start_time
            error_results = {
                'experiment_name': self.name,
                'pipeline_result': None,
                'model_metrics': {},
                'execution_time': execution_time,
                'input_shape': X.shape,
                'output_shape': None,
                'feature_reduction': 0.0,
                'success': False,
                'error': str(e)
            }
            
            self.results_ = error_results
            return error_results
    
    def validate(self) -> bool:
        """
        Validate the experiment configuration.
        
        Returns:
            True if valid, False otherwise
        """
        try:
            # Check pipeline
            if not hasattr(self.pipeline, 'run'):
                return False
            
            # Check model if provided
            if self.model and not hasattr(self.model, 'fit'):
                return False
            
            return True
        except Exception:
            return False


class BasicExperimentRunner(ExperimentRunner):
    """
    Basic experiment runner for sequential execution.
    
    This runner executes experiments one by one and collects results.
    """
    
    def __init__(self, max_concurrent: int = 1, timeout: Optional[float] = None,
                 tracker=None, save_artifacts: bool = True):
        super().__init__(max_concurrent, timeout)
        self.tracker = tracker
        self.save_artifacts = save_artifacts
        self.logger = logging.getLogger(__name__)
        
        # Performance monitoring
        self.timer = Timer()
        self.memory_monitor = MemoryMonitor()
    
    def add_experiment(self, experiment: BaseExperiment) -> 'BasicExperimentRunner':
        """
        Add an experiment to the runner.
        
        Args:
            experiment: Experiment to add
            
        Returns:
            Self for method chaining
        """
        if not experiment.validate():
            raise ValueError(f"Invalid experiment configuration: {experiment.name}")
        
        self.experiments.append(experiment)
        self.logger.info(f"Added experiment: {experiment.name}")
        return self
    
    def run_experiment(self, experiment: BaseExperiment, 
                      X: pd.DataFrame, y: pd.Series) -> ExperimentResult:
        """
        Run a single experiment.
        
        Args:
            experiment: Experiment to run
            X: Feature matrix
            y: Target vector
            
        Returns:
            ExperimentResult with execution details
        """
        start_time = datetime.now()
        
        # Log experiment start
        if self.tracker:
            self.tracker.log_experiment_start(experiment)
        
        self.logger.info(f"Starting experiment: {experiment.name}")
        
        try:
            # Start monitoring
            self.memory_monitor.start_monitoring()
            
            with self.timer.measure(f"experiment_{experiment.name}"):
                # Run experiment with timeout
                if self.timeout:
                    # TODO: Implement timeout handling
                    pass
                
                experiment_results = experiment.run(X, y)
            
            # Stop monitoring
            self.memory_monitor.stop_monitoring()
            
            # Create result object
            end_time = datetime.now()
            
            # Extract metrics
            metrics = {}
            if experiment_results.get('model_metrics'):
                metrics.update(experiment_results['model_metrics'])
            
            # Add performance metrics
            timing_results = self.timer.get_all_results()
            if f"experiment_{experiment.name}" in timing_results:
                timing_list = timing_results[f"experiment_{experiment.name}"]
                if timing_list:
                    metrics['execution_time'] = timing_list[-1].duration_seconds
            
            memory_stats = self.memory_monitor.get_memory_stats()
            if memory_stats:
                metrics['peak_memory_mb'] = memory_stats.get('process_memory', {}).get('max_mb', 0)
            
            # Create artifacts
            artifacts = {}
            if self.save_artifacts:
                artifacts['pipeline_result'] = experiment_results.get('pipeline_result')
                artifacts['memory_stats'] = memory_stats
                artifacts['timing_results'] = timing_results
            
            result = ExperimentResult(
                experiment_name=experiment.name,
                status=ExperimentStatus.COMPLETED if experiment_results['success'] else ExperimentStatus.FAILED,
                start_time=start_time,
                end_time=end_time,
                pipeline_result=experiment_results.get('pipeline_result'),
                metrics=metrics,
                artifacts=artifacts,
                error=experiment_results.get('error'),
                metadata={
                    'input_shape': experiment_results.get('input_shape'),
                    'output_shape': experiment_results.get('output_shape'),
                    'feature_reduction': experiment_results.get('feature_reduction'),
                    'config': experiment.config.__dict__ if hasattr(experiment, 'config') else {}
                }
            )
            
            # Log metrics
            if self.tracker:
                for metric_name, metric_value in metrics.items():
                    self.tracker.log_metric(experiment.name, metric_name, metric_value)
                
                # Log artifacts
                for artifact_name, artifact_data in artifacts.items():
                    self.tracker.log_artifact(experiment.name, artifact_name, artifact_data)
                
                # Log experiment end
                self.tracker.log_experiment_end(experiment, result)
            
            self.logger.info(f"Completed experiment: {experiment.name} "
                           f"(Duration: {result.duration:.2f}s, Success: {result.success})")
            
            return result
            
        except Exception as e:
            end_time = datetime.now()
            
            error_result = ExperimentResult(
                experiment_name=experiment.name,
                status=ExperimentStatus.FAILED,
                start_time=start_time,
                end_time=end_time,
                pipeline_result=None,
                metrics={},
                artifacts={},
                error=str(e),
                metadata={'config': experiment.config.__dict__ if hasattr(experiment, 'config') else {}}
            )
            
            # Log error
            if self.tracker:
                self.tracker.log_experiment_end(experiment, error_result)
            
            self.logger.error(f"Failed experiment: {experiment.name} - {str(e)}")
            
            return error_result
    
    def run_all(self, X: pd.DataFrame, y: pd.Series) -> List[ExperimentResult]:
        """
        Run all experiments sequentially.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            List of ExperimentResult objects
        """
        self.logger.info(f"Starting {len(self.experiments)} experiments")
        
        results = []
        
        for experiment in self.experiments:
            result = self.run_experiment(experiment, X, y)
            results.append(result)
            self.results.append(result)
        
        self.logger.info(f"Completed all experiments. Success rate: "
                        f"{sum(1 for r in results if r.success)}/{len(results)}")
        
        return results
    
    def get_summary(self) -> pd.DataFrame:
        """
        Get a summary of all experiment results.
        
        Returns:
            DataFrame with experiment summaries
        """
        if not self.results:
            return pd.DataFrame()
        
        summary_data = []
        
        for result in self.results:
            row = {
                'experiment_name': result.experiment_name,
                'status': result.status.value,
                'duration_seconds': result.duration,
                'success': result.success,
                'error': result.error
            }
            
            # Add metrics
            row.update(result.metrics)
            
            # Add metadata
            if result.metadata:
                row.update({
                    f"meta_{k}": v for k, v in result.metadata.items()
                    if isinstance(v, (int, float, str, bool))
                })
            
            summary_data.append(row)
        
        return pd.DataFrame(summary_data)
    
    def save_results(self, path: str, format: str = 'csv') -> None:
        """
        Save experiment results to file.
        
        Args:
            path: Output file path
            format: Output format ('csv', 'json', 'parquet')
        """
        summary_df = self.get_summary()
        
        if format == 'csv':
            summary_df.to_csv(path, index=False)
        elif format == 'json':
            summary_df.to_json(path, orient='records', indent=2)
        elif format == 'parquet':
            summary_df.to_parquet(path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        self.logger.info(f"Saved experiment results to {path}")


class ConcurrentExperimentRunner(BasicExperimentRunner):
    """
    Concurrent experiment runner for parallel execution.
    
    This runner can execute multiple experiments concurrently using
    thread pools or process pools.
    """
    
    def __init__(self, max_concurrent: int = 4, timeout: Optional[float] = None,
                 tracker=None, save_artifacts: bool = True, 
                 executor_type: str = 'thread'):
        super().__init__(max_concurrent, timeout, tracker, save_artifacts)
        self.executor_type = executor_type
        
        if executor_type not in ['thread', 'process']:
            raise ValueError("executor_type must be 'thread' or 'process'")
    
    def run_all(self, X: pd.DataFrame, y: pd.Series) -> List[ExperimentResult]:
        """
        Run all experiments concurrently.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            List of ExperimentResult objects
        """
        self.logger.info(f"Starting {len(self.experiments)} experiments concurrently "
                        f"(max_workers: {self.max_concurrent})")
        
        # Choose executor type
        if self.executor_type == 'thread':
            executor_class = ThreadPoolExecutor
        else:
            executor_class = ProcessPoolExecutor
        
        results = []
        
        with executor_class(max_workers=self.max_concurrent) as executor:
            # Submit all experiments
            future_to_experiment = {
                executor.submit(self.run_experiment, experiment, X, y): experiment
                for experiment in self.experiments
            }
            
            # Collect results
            for future in as_completed(future_to_experiment, timeout=self.timeout):
                experiment = future_to_experiment[future]
                try:
                    result = future.result()
                    results.append(result)
                    self.results.append(result)
                except Exception as e:
                    # Create error result
                    error_result = ExperimentResult(
                        experiment_name=experiment.name,
                        status=ExperimentStatus.FAILED,
                        start_time=datetime.now(),
                        end_time=datetime.now(),
                        pipeline_result=None,
                        metrics={},
                        artifacts={},
                        error=str(e),
                        metadata={}
                    )
                    results.append(error_result)
                    self.results.append(error_result)
                    self.logger.error(f"Experiment {experiment.name} failed: {str(e)}")
        
        self.logger.info(f"Completed all experiments. Success rate: "
                        f"{sum(1 for r in results if r.success)}/{len(results)}")
        
        return results 