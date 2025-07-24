"""
Distributed experiment runner using Dask.

This module provides experiment runners that use Dask for parallel
execution of multiple experiments or method combinations.
"""

import logging
import time
from typing import Any, Dict, List, Optional

import pandas as pd
from dask.distributed import Client, LocalCluster

from src.interfaces.experiment import ExperimentResult, ExperimentRunner, ExperimentStatus
from src.implementations.pipelines.distributed import DaskPipeline
from src.utils import setup_experiment_logging


class DistributedExperimentRunner(ExperimentRunner):
    """
    Distributed experiment runner using Dask.
    
    This runner can execute multiple experiments in parallel across Dask workers,
    significantly speeding up experiment-heavy workloads like method comparison.
    
    Parameters:
        n_workers (int, optional): Number of Dask workers. None = auto.
        scheduler (str): Dask scheduler ('threads', 'processes', 'distributed').
        memory_limit (str): Memory limit per worker. Default is '4GB'.
        use_existing_client (bool): Use existing Dask client if available. Default is True.
    
    Attributes:
        client (Client): Dask distributed client.
        cluster (LocalCluster): Dask cluster (if created).
        experiments (List): List of experiments to run.
    
    Example:
        >>> runner = DistributedExperimentRunner(n_workers=4, scheduler='threads')
        >>> results = runner.run_experiments([exp1, exp2, exp3], X, y)
        >>> runner.close()
    """
    
    def __init__(
        self,
        n_workers: Optional[int] = None,
        scheduler: str = 'threads',
        memory_limit: str = '4GB',
        use_existing_client: bool = True,
    ):
        self.n_workers = n_workers
        self.scheduler = scheduler
        self.memory_limit = memory_limit
        self.use_existing_client = use_existing_client
        
        self.client: Optional[Client] = None
        self.cluster: Optional[LocalCluster] = None
        self.created_cluster = False
        self.experiments: List = []
        self.results: List[ExperimentResult] = []
        
        self._logger = logging.getLogger(__name__)
    
    def _initialize_client(self):
        """Initialize Dask client."""
        if self.client is not None:
            return
        
        try:
            if self.use_existing_client:
                self.client = Client.current()
                self._logger.info("Using existing Dask client")
                return
        except ValueError:
            pass
        
        # Create new client
        if self.scheduler == 'distributed':
            self.cluster = LocalCluster(
                n_workers=self.n_workers,
                threads_per_worker=1,
                memory_limit=self.memory_limit,
                silence_logs=logging.ERROR,
            )
            self.client = Client(self.cluster)
            self.created_cluster = True
            self._logger.info(f"Created Dask cluster: {self.n_workers} workers")
    
    def add_experiment(self, experiment) -> "DistributedExperimentRunner":
        """
        Add an experiment to the runner.
        
        Args:
            experiment: Experiment instance
        
        Returns:
            Self for method chaining
        """
        self.experiments.append(experiment)
        return self
    
    def run_experiment(self, experiment, X: pd.DataFrame, y: pd.Series) -> ExperimentResult:
        """
        Run a single experiment.
        
        Args:
            experiment: Experiment instance
            X: Feature matrix
            y: Target vector
        
        Returns:
            ExperimentResult
        """
        return self._run_single_experiment(experiment, X, y)
    
    def run_all(self, X: pd.DataFrame, y: pd.Series) -> List[ExperimentResult]:
        """
        Run all experiments.
        
        Args:
            X: Feature matrix
            y: Target vector
        
        Returns:
            List of ExperimentResult objects
        """
        return self.run_experiments(experiments=self.experiments, X=X, y=y, parallel=True)
    
    def get_summary(self) -> pd.DataFrame:
        """
        Get a summary of all experiment results.
        
        Returns:
            DataFrame with experiment summaries
        """
        if not hasattr(self, 'results') or not self.results:
            return pd.DataFrame()
        
        summary_data = []
        for result in self.results:
            summary_data.append({
                "experiment_name": result.experiment_name,
                "status": result.status.value,
                "duration": result.duration,
                "error": result.error,
            })
        
        return pd.DataFrame(summary_data)
    
    def save_results(self, path: str, format: str = "csv") -> None:
        """
        Save experiment results to file.
        
        Args:
            path: Output file path
            format: Output format ('csv', 'json', 'parquet')
        """
        summary = self.get_summary()
        
        if format == "csv":
            summary.to_csv(path, index=False)
        elif format == "json":
            summary.to_json(path, orient='records', indent=2)
        elif format == "parquet":
            summary.to_parquet(path, index=False)
        else:
            raise ValueError(f"Unknown format: {format}")
        
        self._logger.info(f"Saved results to {path}")
    
    def run_experiments(
        self,
        experiments: Optional[List] = None,
        X: Optional[pd.DataFrame] = None,
        y: Optional[pd.Series] = None,
        parallel: bool = True,
    ) -> List[ExperimentResult]:
        """
        Run multiple experiments in parallel.
        
        Args:
            experiments: List of experiments (uses self.experiments if None)
            X: Feature matrix
            y: Target vector
            parallel: Whether to run in parallel (True) or sequential (False)
        
        Returns:
            List of ExperimentResult objects
        """
        experiments = experiments or self.experiments
        
        if not experiments:
            raise ValueError("No experiments to run")
        
        if X is None or y is None:
            raise ValueError("X and y are required")
        
        self._logger.info(f"Running {len(experiments)} experiments")
        
        # Initialize client for parallel execution
        if parallel:
            self._initialize_client()
        
        results = []
        start_time = time.time()
        
        if parallel and self.scheduler == 'distributed' and self.client:
            # Use Dask distributed for true parallel execution
            futures = []
            for exp in experiments:
                future = self.client.submit(self._run_single_experiment, exp, X, y)
                futures.append((exp.name, future))
            
            # Collect results
            for exp_name, future in futures:
                try:
                    result = future.result(timeout=600)  # 10 minute timeout per experiment
                    results.append(result)
                    self._logger.info(f"Completed: {exp_name}")
                except Exception as e:
                    self._logger.error(f"Failed: {exp_name} - {str(e)}")
                    results.append(ExperimentResult(
                        experiment_name=exp_name,
                        status=ExperimentStatus.FAILED,
                        results={},
                        metrics={},
                        artifacts={},
                        execution_time=0.0,
                        error_message=str(e),
                        metadata={}
                    ))
        else:
            # Sequential or threaded execution
            for exp in experiments:
                result = self._run_single_experiment(exp, X, y)
                results.append(result)
                self._logger.info(f"Completed: {exp.name}")
        
        total_time = time.time() - start_time
        self._logger.info(f"All experiments completed in {total_time:.2f}s")
        
        # Store results for get_summary()
        self.results = results
        
        return results
    
    def _run_single_experiment(self, experiment, X: pd.DataFrame, y: pd.Series) -> ExperimentResult:
        """
        Run a single experiment.
        
        Args:
            experiment: Experiment instance
            X: Feature matrix
            y: Target vector
        
        Returns:
            ExperimentResult
        """
        from datetime import datetime
        
        start_time_dt = datetime.now()
        
        try:
            # Run the experiment
            results_dict = experiment.run(X, y)
            
            # Create ExperimentResult
            result = ExperimentResult(
                experiment_name=experiment.name,
                status=ExperimentStatus.COMPLETED,
                start_time=start_time_dt,
                end_time=datetime.now(),
                pipeline_result=results_dict.get('pipeline_result'),
                metrics=results_dict.get('metrics', {}),
                artifacts=results_dict.get('artifacts', {}),
                error=None,
                metadata=results_dict.get('metadata', {})
            )
            
        except Exception as e:
            result = ExperimentResult(
                experiment_name=experiment.name,
                status=ExperimentStatus.FAILED,
                start_time=start_time_dt,
                end_time=datetime.now(),
                pipeline_result=None,
                metrics={},
                artifacts={},
                error=str(e),
                metadata={}
            )
        
        return result
    
    def close(self):
        """Clean up Dask resources."""
        if self.client and self.created_cluster:
            try:
                self.client.close()
            except:
                pass
        
        if self.cluster and self.created_cluster:
            try:
                self.cluster.close()
            except:
                pass


def run_parallel_method_combinations(
    method_combinations: List[Dict[str, Any]],
    X: pd.DataFrame,
    y: pd.Series,
    n_workers: Optional[int] = None,
    timeout_per_combination: int = 300,
) -> List[Dict[str, Any]]:
    """
    Run multiple method combinations in parallel using Dask.
    
    This is useful for the "find best methods" functionality where we need
    to test many different method configurations.
    
    Args:
        method_combinations: List of method combination dictionaries
        X: Feature matrix
        y: Target vector
        n_workers: Number of parallel workers
        timeout_per_combination: Timeout per combination in seconds
    
    Returns:
        List of results for each combination
    
    Example:
        >>> from src.utils import generate_method_combinations
        >>> combinations = generate_method_combinations(large_dataset=False)
        >>> results = run_parallel_method_combinations(combinations[:10], X, y, n_workers=4)
    """
    from dask import delayed
    import dask
    
    logger = logging.getLogger(__name__)
    logger.info(f"Testing {len(method_combinations)} combinations in parallel")
    
    # Configure Dask
    dask.config.set(scheduler='threads', num_workers=n_workers or 4)
    
    # Create delayed tasks
    tasks = []
    for combo in method_combinations:
        task = delayed(_run_single_combination)(combo, X, y, timeout_per_combination)
        tasks.append(task)
    
    # Compute all tasks in parallel
    results = dask.compute(*tasks)
    
    logger.info(f"Completed all {len(results)} combinations")
    
    return list(results)


def _run_single_combination(
    combination: Dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    timeout: int
) -> Dict[str, Any]:
    """
    Run a single method combination.
    
    Args:
        combination: Method combination dictionary
        X: Feature matrix
        y: Target vector
        timeout: Timeout in seconds
    
    Returns:
        Result dictionary
    """
    from cli.run_pipeline import run_feature_selection_pipeline
    
    try:
        # Run the pipeline with this combination
        result_df, report = run_feature_selection_pipeline(
            df=X,
            y_column=y.name if hasattr(y, 'name') else 'target',
            methods_to_run=combination.get('config'),
            timeout=timeout,
            output_dir=None,  # Don't save during parallel testing
            verbose=False,
        )
        
        return {
            "combination_name": combination.get('name', 'Unknown'),
            "status": "success",
            "n_features_selected": result_df.shape[1] - 1,  # Exclude target
            "report": report,
        }
    
    except Exception as e:
        return {
            "combination_name": combination.get('name', 'Unknown'),
            "status": "failed",
            "error": str(e),
            "n_features_selected": 0,
        }

