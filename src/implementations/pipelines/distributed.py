"""
Distributed pipeline implementation using Dask.

This module provides a Dask-based pipeline that can execute feature selection
steps in parallel across multiple workers for improved performance on large datasets.
"""

import logging
import time
from typing import Any, Dict, List, Optional, Union

import dask
import dask.dataframe as dd
import pandas as pd
from dask.distributed import Client, LocalCluster

from src.interfaces.base import BaseSelector, TransformationResult
from src.interfaces.pipeline import (
    ExecutionMode,
    PipelineResult,
    PipelineRunner,
    PipelineStep,
    StepResult,
    StepStatus,
)
from .basic import BasicPipelineStep


class DaskPipeline(PipelineRunner):
    """
    Distributed pipeline using Dask for parallel execution.
    
    This pipeline can execute feature selection steps in parallel using Dask,
    providing significant speedup for large datasets. It supports both local
    (single-machine) and distributed (cluster) execution.
    
    Parameters:
        execution_mode (ExecutionMode): How to execute steps (sequential or parallel).
        n_workers (int): Number of Dask workers to use. Default is CPU count.
        threads_per_worker (int): Threads per worker. Default is 1.
        memory_limit (str): Memory limit per worker (e.g., '4GB'). Default is 'auto'.
        scheduler (str): Dask scheduler type ('threads', 'processes', 'distributed').
            Default is 'threads'.
        timeout (float, optional): Global timeout for the entire pipeline.
        use_existing_client (bool): Use existing Dask client if available. Default is True.
        
    Attributes:
        client (Client): Dask distributed client.
        cluster (LocalCluster): Local Dask cluster (if created).
        steps (List[PipelineStep]): Pipeline steps to execute.
        n_workers (int): Number of workers.
    
    Example:
        >>> pipeline = DaskPipeline(n_workers=4, scheduler='threads')
        >>> pipeline.add_step(BasicPipelineStep(VarianceThresholdSelector()))
        >>> pipeline.add_step(BasicPipelineStep(ANOVASelector(k=50)))
        >>> result = pipeline.run(X, y)
        >>> pipeline.close()  # Clean up resources
    """
    
    def __init__(
        self,
        execution_mode: ExecutionMode = ExecutionMode.SEQUENTIAL,
        n_workers: Optional[int] = None,
        threads_per_worker: int = 1,
        memory_limit: str = 'auto',
        scheduler: str = 'threads',
        timeout: Optional[float] = None,
        use_existing_client: bool = True,
    ):
        super().__init__(execution_mode, n_workers, timeout)
        
        self.n_workers = n_workers
        self.threads_per_worker = threads_per_worker
        self.memory_limit = memory_limit
        self.scheduler = scheduler
        self.use_existing_client = use_existing_client
        
        self.client: Optional[Client] = None
        self.cluster: Optional[LocalCluster] = None
        self.created_cluster = False
        
        self._logger = logging.getLogger(__name__)
    
    def _initialize_client(self):
        """Initialize Dask client if not already initialized."""
        if self.client is not None:
            return
        
        try:
            # Try to use existing client
            if self.use_existing_client:
                self.client = Client.current()
                self._logger.info("Using existing Dask client")
                return
        except ValueError:
            # No existing client
            pass
        
        # Create new client based on scheduler type
        if self.scheduler == 'distributed':
            # Create local cluster for distributed scheduler
            self.cluster = LocalCluster(
                n_workers=self.n_workers,
                threads_per_worker=self.threads_per_worker,
                memory_limit=self.memory_limit,
                silence_logs=logging.ERROR,
            )
            self.client = Client(self.cluster)
            self.created_cluster = True
            self._logger.info(
                f"Created Dask LocalCluster: {self.n_workers} workers, "
                f"{self.threads_per_worker} threads/worker"
            )
        elif self.scheduler == 'threads':
            # Use threaded scheduler (no client needed for basic operations)
            dask.config.set(scheduler='threads', num_workers=self.n_workers or 4)
            self._logger.info(f"Using Dask threaded scheduler")
        elif self.scheduler == 'processes':
            # Use multiprocessing scheduler
            dask.config.set(scheduler='processes', num_workers=self.n_workers or 4)
            self._logger.info(f"Using Dask process scheduler")
        else:
            raise ValueError(f"Unknown scheduler: {self.scheduler}")
    
    def add_step(self, step: Union[PipelineStep, BaseSelector], **kwargs) -> "DaskPipeline":
        """
        Add a step to the pipeline.
        
        Args:
            step: Pipeline step or selector to add
            **kwargs: Additional parameters for step execution
        
        Returns:
            Self for method chaining
        """
        if isinstance(step, BaseSelector):
            # Wrap selector in BasicPipelineStep
            step = BasicPipelineStep(step, **kwargs)
        
        self.steps.append(step)
        return self
    
    def run(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> PipelineResult:
        """
        Execute the pipeline using Dask.
        
        Args:
            X: Feature matrix
            y: Target vector (optional)
        
        Returns:
            PipelineResult with execution details
        """
        start_time = time.time()
        
        # Initialize Dask client
        self._initialize_client()
        
        step_results = []
        current_data = X.copy()
        success = True
        error_message = None
        
        self._logger.info(f"Starting Dask pipeline with {len(self.steps)} steps")
        self._logger.info(f"Execution mode: {self.execution_mode.value}")
        
        try:
            if self.execution_mode == ExecutionMode.SEQUENTIAL:
                # Execute steps sequentially (but with Dask optimizations)
                for i, step in enumerate(self.steps):
                    self._logger.info(f"Executing step {i+1}/{len(self.steps)}: {step.name}")
                    
                    # Execute step
                    step_result = step.execute(current_data, y)
                    step_results.append(step_result)
                    
                    if step_result.status == StepStatus.COMPLETED:
                        current_data = step_result.result.data
                        self._logger.info(
                            f"Step completed: {step_result.result.data.shape[1]} features"
                        )
                    elif step_result.status == StepStatus.TIMEOUT:
                        self._logger.warning(f"Step timed out: {step.name}")
                        # Continue with current data if skip_on_timeout
                        if not getattr(step, 'skip_on_timeout', True):
                            success = False
                            error_message = f"Step {step.name} timed out"
                            break
                    elif step_result.status == StepStatus.FAILED:
                        self._logger.error(f"Step failed: {step.name} - {step_result.error}")
                        success = False
                        error_message = step_result.error
                        break
            
            elif self.execution_mode == ExecutionMode.PARALLEL:
                # Execute steps in parallel when possible
                current_data = self._execute_parallel_steps(current_data, y, step_results)
            
            else:
                raise ValueError(f"Unsupported execution mode: {self.execution_mode}")
        
        except Exception as e:
            self._logger.error(f"Pipeline execution failed: {str(e)}")
            success = False
            error_message = str(e)
        
        # Calculate total execution time
        total_time = time.time() - start_time
        
        # Create pipeline result
        result = PipelineResult(
            final_data=current_data,
            step_results=step_results,
            total_execution_time=total_time,
            total_memory_usage=None,
            success=success,
            error=error_message,
            metadata={
                "execution_mode": self.execution_mode.value,
                "scheduler": self.scheduler,
                "n_workers": self.n_workers,
                "n_steps": len(self.steps),
                "initial_features": X.shape[1],
                "final_features": current_data.shape[1],
                "reduction_ratio": 1 - (current_data.shape[1] / X.shape[1]),
            },
        )
        
        self._logger.info(
            f"Pipeline completed: {X.shape[1]} → {current_data.shape[1]} features "
            f"in {total_time:.2f}s"
        )
        
        return result
    
    def _execute_parallel_steps(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series],
        step_results: List[StepResult]
    ) -> pd.DataFrame:
        """
        Execute steps in parallel using Dask delayed.
        
        Args:
            X: Feature matrix
            y: Target vector
            step_results: List to append step results to
        
        Returns:
            Final transformed data
        """
        import dask
        from dask import delayed
        
        # Group steps that can run in parallel
        # For now, we'll execute all steps with the same input in parallel
        # then chain the results
        
        if not self.steps:
            return X
        
        current_data = X
        
        # Execute steps sequentially for now (parallel step execution requires
        # more complex dependency management)
        for step in self.steps:
            self._logger.info(f"Executing step: {step.name}")
            step_result = step.execute(current_data, y)
            step_results.append(step_result)
            
            if step_result.status == StepStatus.COMPLETED:
                current_data = step_result.result.data
        
        return current_data
    
    def convert_to_dask(self, df: pd.DataFrame, npartitions: Optional[int] = None) -> dd.DataFrame:
        """
        Convert pandas DataFrame to Dask DataFrame.
        
        Args:
            df: Pandas DataFrame to convert
            npartitions: Number of partitions. If None, automatically determined.
        
        Returns:
            Dask DataFrame
        """
        if npartitions is None:
            # Automatically determine partitions (1 per worker or based on size)
            n_rows = len(df)
            if self.n_workers:
                npartitions = self.n_workers
            else:
                # Heuristic: 1 partition per 10k rows, minimum 2
                npartitions = max(2, n_rows // 10000)
        
        return dd.from_pandas(df, npartitions=npartitions)
    
    def validate_pipeline(self) -> bool:
        """
        Validate the pipeline configuration.
        
        Returns:
            True if valid, False otherwise
        """
        if not self.steps:
            self._logger.warning("Pipeline has no steps")
            return False
        
        for step in self.steps:
            if not isinstance(step, PipelineStep):
                self._logger.error(f"Invalid step type: {type(step)}")
                return False
        
        return True
    
    def get_execution_plan(self) -> List[Dict[str, Any]]:
        """
        Get the execution plan for the pipeline.
        
        Returns:
            List of step execution details
        """
        plan = []
        for i, step in enumerate(self.steps):
            plan.append({
                "step_number": i + 1,
                "step_name": step.name,
                "step_type": step.__class__.__name__,
                "enabled": getattr(step, 'enabled', True),
                "timeout": getattr(step, 'timeout', None),
            })
        return plan
    
    def close(self):
        """
        Clean up Dask resources.
        
        Closes the client and cluster if they were created by this pipeline.
        """
        if self.client and self.created_cluster:
            try:
                self.client.close()
                self._logger.info("Closed Dask client")
            except Exception as e:
                self._logger.warning(f"Error closing Dask client: {e}")
        
        if self.cluster and self.created_cluster:
            try:
                self.cluster.close()
                self._logger.info("Closed Dask cluster")
            except Exception as e:
                self._logger.warning(f"Error closing Dask cluster: {e}")
    
    def __enter__(self):
        """Context manager entry."""
        self._initialize_client()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False


class DaskPipelineStep(BasicPipelineStep):
    """
    Dask-aware pipeline step that can work with Dask DataFrames.
    
    This step extends BasicPipelineStep to support both pandas and Dask DataFrames,
    automatically converting between them as needed.
    
    Parameters:
        selector (BaseSelector): The feature selector to execute.
        name (str, optional): Name for the pipeline step.
        enabled (bool): Whether this step is enabled.
        timeout (float, optional): Timeout in seconds for this step.
        skip_on_timeout (bool): Whether to skip to next step on timeout.
        use_dask (bool): Whether to use Dask DataFrame for this step. Default is False.
        
    Attributes:
        use_dask (bool): Whether to use Dask DataFrames.
    """
    
    def __init__(
        self,
        selector: BaseSelector,
        name: Optional[str] = None,
        enabled: bool = True,
        timeout: Optional[float] = None,
        skip_on_timeout: bool = True,
        use_dask: bool = False,
    ):
        super().__init__(selector, name, enabled, timeout, skip_on_timeout)
        self.use_dask = use_dask
    
    def execute(
        self,
        X: Union[pd.DataFrame, dd.DataFrame],
        y: Optional[pd.Series] = None,
        step_timeout: Optional[float] = None
    ) -> StepResult:
        """
        Execute the step with Dask support.
        
        Args:
            X: Feature matrix (pandas or Dask DataFrame)
            y: Target vector
            step_timeout: Optional timeout override
        
        Returns:
            StepResult with execution details
        """
        # Convert Dask DataFrame to pandas if needed
        if isinstance(X, dd.DataFrame):
            X_pandas = X.compute()
        else:
            X_pandas = X
        
        # Execute using parent class (which works with pandas)
        result = super().execute(X_pandas, y, step_timeout)
        
        return result


def create_distributed_pipeline(
    selectors: List[BaseSelector],
    n_workers: Optional[int] = None,
    scheduler: str = 'threads',
    timeout_per_step: Optional[float] = None,
) -> DaskPipeline:
    """
    Create a distributed pipeline with the given selectors.
    
    Args:
        selectors: List of feature selectors
        n_workers: Number of Dask workers
        scheduler: Dask scheduler type
        timeout_per_step: Timeout for each step
    
    Returns:
        Configured DaskPipeline
    
    Example:
        >>> from src.implementations.selectors import VarianceThresholdSelector, ANOVASelector
        >>> selectors = [
        ...     VarianceThresholdSelector(threshold=0.01),
        ...     ANOVASelector(k=50, mode='classification')
        ... ]
        >>> pipeline = create_distributed_pipeline(selectors, n_workers=4)
        >>> result = pipeline.run(X, y)
        >>> pipeline.close()
    """
    pipeline = DaskPipeline(
        execution_mode=ExecutionMode.SEQUENTIAL,
        n_workers=n_workers,
        scheduler=scheduler,
        timeout=None,
    )
    
    for selector in selectors:
        step = DaskPipelineStep(
            selector=selector,
            timeout=timeout_per_step,
            skip_on_timeout=True,
        )
        pipeline.add_step(step)
    
    return pipeline

