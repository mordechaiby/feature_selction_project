"""
Experiment tracking implementations for the feature selection system.

This module provides concrete implementations of experiment trackers
for logging and monitoring experiment execution.
"""

import json
import logging
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.interfaces.base import BaseExperiment
from src.interfaces.experiment import ExperimentResult, ExperimentStatus, ExperimentTracker


class FileExperimentTracker(ExperimentTracker):
    """
    File-based experiment tracker.
    
    This tracker saves experiment logs and results to local files
    in a structured directory format.
    """
    
    def __init__(self, base_path: str = "experiments", 
                 save_artifacts: bool = True,
                 compress_artifacts: bool = True):
        self.base_path = Path(base_path)
        self.save_artifacts = save_artifacts
        self.compress_artifacts = compress_artifacts
        self.logger = logging.getLogger(__name__)
        
        # Create directory structure
        self.base_path.mkdir(parents=True, exist_ok=True)
        (self.base_path / "logs").mkdir(exist_ok=True)
        (self.base_path / "metrics").mkdir(exist_ok=True)
        (self.base_path / "artifacts").mkdir(exist_ok=True)
        (self.base_path / "results").mkdir(exist_ok=True)
        
        # Initialize tracking files
        self.experiments_file = self.base_path / "experiments.json"
        self.metrics_file = self.base_path / "metrics.json"
        
        # Load existing data
        self.experiments_data = self._load_json_file(self.experiments_file)
        self.metrics_data = self._load_json_file(self.metrics_file)
    
    def _load_json_file(self, file_path: Path) -> Dict[str, Any]:
        """Load JSON file or return empty dict if not exists."""
        if file_path.exists():
            try:
                with open(file_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                self.logger.warning(f"Failed to load {file_path}: {e}")
        return {}
    
    def _save_json_file(self, file_path: Path, data: Dict[str, Any]) -> None:
        """Save data to JSON file."""
        try:
            with open(file_path, 'w') as f:
                json.dump(data, f, indent=2, default=str)
        except Exception as e:
            self.logger.error(f"Failed to save {file_path}: {e}")
    
    def log_experiment_start(self, experiment: BaseExperiment) -> None:
        """
        Log the start of an experiment.
        
        Args:
            experiment: Experiment that started
        """
        start_time = datetime.now()
        
        experiment_data = {
            'name': experiment.name,
            'start_time': start_time.isoformat(),
            'status': 'running',
            'metadata': experiment.metadata_ if hasattr(experiment, 'metadata_') else {}
        }
        
        self.experiments_data[experiment.name] = experiment_data
        self._save_json_file(self.experiments_file, self.experiments_data)
        
        # Create experiment log file
        log_file = self.base_path / "logs" / f"{experiment.name}.log"
        with open(log_file, 'w') as f:
            f.write(f"[{start_time.isoformat()}] Experiment started: {experiment.name}\n")
        
        self.logger.info(f"Logged experiment start: {experiment.name}")
    
    def log_experiment_end(self, experiment: BaseExperiment, 
                          result: ExperimentResult) -> None:
        """
        Log the end of an experiment.
        
        Args:
            experiment: Experiment that ended
            result: Experiment result
        """
        end_time = datetime.now()
        
        # Update experiment data
        if experiment.name in self.experiments_data:
            self.experiments_data[experiment.name].update({
                'end_time': end_time.isoformat(),
                'status': result.status.value,
                'duration_seconds': result.duration,
                'success': result.success,
                'error': result.error
            })
        
        self._save_json_file(self.experiments_file, self.experiments_data)
        
        # Append to log file
        log_file = self.base_path / "logs" / f"{experiment.name}.log"
        with open(log_file, 'a') as f:
            f.write(f"[{end_time.isoformat()}] Experiment ended: {experiment.name} "
                   f"(Status: {result.status.value}, Duration: {result.duration:.2f}s)\n")
            if result.error:
                f.write(f"[{end_time.isoformat()}] Error: {result.error}\n")
        
        # Save detailed result
        result_file = self.base_path / "results" / f"{experiment.name}.json"
        result_data = {
            'experiment_name': result.experiment_name,
            'status': result.status.value,
            'start_time': result.start_time.isoformat(),
            'end_time': result.end_time.isoformat() if result.end_time else None,
            'duration_seconds': result.duration,
            'success': result.success,
            'error': result.error,
            'metrics': result.metrics,
            'metadata': result.metadata
        }
        
        self._save_json_file(result_file, result_data)
        
        # Save artifacts
        if self.save_artifacts and result.artifacts:
            artifact_dir = self.base_path / "artifacts" / experiment.name
            artifact_dir.mkdir(parents=True, exist_ok=True)
            
            for artifact_name, artifact_data in result.artifacts.items():
                artifact_file = artifact_dir / f"{artifact_name}.pkl"
                try:
                    with open(artifact_file, 'wb') as f:
                        pickle.dump(artifact_data, f)
                except Exception as e:
                    self.logger.warning(f"Failed to save artifact {artifact_name}: {e}")
        
        self.logger.info(f"Logged experiment end: {experiment.name}")
    
    def log_metric(self, experiment_name: str, metric_name: str, 
                  value: float, step: Optional[int] = None) -> None:
        """
        Log a metric value.
        
        Args:
            experiment_name: Name of the experiment
            metric_name: Name of the metric
            value: Metric value
            step: Optional step number
        """
        timestamp = datetime.now().isoformat()
        
        if experiment_name not in self.metrics_data:
            self.metrics_data[experiment_name] = {}
        
        if metric_name not in self.metrics_data[experiment_name]:
            self.metrics_data[experiment_name][metric_name] = []
        
        metric_entry = {
            'timestamp': timestamp,
            'value': value,
            'step': step
        }
        
        self.metrics_data[experiment_name][metric_name].append(metric_entry)
        self._save_json_file(self.metrics_file, self.metrics_data)
        
        # Also save to individual metric file
        metric_file = self.base_path / "metrics" / f"{experiment_name}_{metric_name}.json"
        metric_data = self.metrics_data[experiment_name][metric_name]
        self._save_json_file(metric_file, metric_data)
        
        self.logger.debug(f"Logged metric: {experiment_name}.{metric_name} = {value}")
    
    def log_artifact(self, experiment_name: str, artifact_name: str, 
                    artifact: Any) -> None:
        """
        Log an artifact.
        
        Args:
            experiment_name: Name of the experiment
            artifact_name: Name of the artifact
            artifact: Artifact data
        """
        if not self.save_artifacts:
            return
        
        artifact_dir = self.base_path / "artifacts" / experiment_name
        artifact_dir.mkdir(parents=True, exist_ok=True)
        
        artifact_file = artifact_dir / f"{artifact_name}.pkl"
        
        try:
            with open(artifact_file, 'wb') as f:
                pickle.dump(artifact, f)
            
            self.logger.debug(f"Logged artifact: {experiment_name}.{artifact_name}")
        except Exception as e:
            self.logger.warning(f"Failed to save artifact {artifact_name}: {e}")
    
    def get_experiment_history(self, experiment_name: Optional[str] = None) -> List[ExperimentResult]:
        """
        Get experiment history.
        
        Args:
            experiment_name: Optional experiment name to filter by
            
        Returns:
            List of historical experiment results
        """
        results = []
        
        results_dir = self.base_path / "results"
        if not results_dir.exists():
            return results
        
        for result_file in results_dir.glob("*.json"):
            if experiment_name and result_file.stem != experiment_name:
                continue
            
            try:
                with open(result_file, 'r') as f:
                    result_data = json.load(f)
                
                # Convert back to ExperimentResult
                result = ExperimentResult(
                    experiment_name=result_data['experiment_name'],
                    status=ExperimentStatus(result_data['status']),
                    start_time=datetime.fromisoformat(result_data['start_time']),
                    end_time=datetime.fromisoformat(result_data['end_time']) if result_data['end_time'] else None,
                    pipeline_result=None,  # Not stored in JSON
                    metrics=result_data['metrics'],
                    artifacts={},  # Artifacts stored separately
                    error=result_data['error'],
                    metadata=result_data['metadata']
                )
                
                results.append(result)
                
            except Exception as e:
                self.logger.warning(f"Failed to load result from {result_file}: {e}")
        
        return results
    
    def get_metrics_dataframe(self, experiment_name: Optional[str] = None) -> pd.DataFrame:
        """
        Get metrics as a DataFrame.
        
        Args:
            experiment_name: Optional experiment name to filter by
            
        Returns:
            DataFrame with metrics data
        """
        data = []
        
        for exp_name, metrics in self.metrics_data.items():
            if experiment_name and exp_name != experiment_name:
                continue
            
            for metric_name, metric_values in metrics.items():
                for entry in metric_values:
                    data.append({
                        'experiment_name': exp_name,
                        'metric_name': metric_name,
                        'value': entry['value'],
                        'step': entry['step'],
                        'timestamp': entry['timestamp']
                    })
        
        return pd.DataFrame(data)


class MLflowTracker(ExperimentTracker):
    """
    MLflow experiment tracker.
    
    This tracker integrates with MLflow for experiment tracking
    and artifact management.
    """
    
    def __init__(self, tracking_uri: Optional[str] = None,
                 experiment_name: str = "feature_selection",
                 artifact_location: Optional[str] = None):
        try:
            import mlflow
            import mlflow.sklearn
            self.mlflow = mlflow
        except ImportError:
            raise ImportError("MLflow is required for MLflowTracker. Install with: pip install mlflow")
        
        self.logger = logging.getLogger(__name__)
        
        # Set tracking URI
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        
        # Set or create experiment
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(
                    experiment_name, 
                    artifact_location=artifact_location
                )
            else:
                experiment_id = experiment.experiment_id
            
            mlflow.set_experiment(experiment_name)
            self.experiment_id = experiment_id
            
        except Exception as e:
            self.logger.error(f"Failed to set up MLflow experiment: {e}")
            raise
    
    def log_experiment_start(self, experiment: BaseExperiment) -> None:
        """
        Log the start of an experiment.
        
        Args:
            experiment: Experiment that started
        """
        try:
            # Start MLflow run
            run = self.mlflow.start_run(run_name=experiment.name)
            
            # Log experiment metadata
            if hasattr(experiment, 'metadata_'):
                for key, value in experiment.metadata_.items():
                    if isinstance(value, (int, float, str, bool)):
                        self.mlflow.log_param(key, value)
            
            # Log experiment config if available
            if hasattr(experiment, 'config'):
                config_dict = experiment.config.__dict__
                for key, value in config_dict.items():
                    if isinstance(value, (int, float, str, bool)):
                        self.mlflow.log_param(f"config_{key}", value)
            
            self.logger.info(f"Started MLflow run for experiment: {experiment.name}")
            
        except Exception as e:
            self.logger.error(f"Failed to start MLflow run: {e}")
    
    def log_experiment_end(self, experiment: BaseExperiment, 
                          result: ExperimentResult) -> None:
        """
        Log the end of an experiment.
        
        Args:
            experiment: Experiment that ended
            result: Experiment result
        """
        try:
            # Log final metrics
            for metric_name, metric_value in result.metrics.items():
                if isinstance(metric_value, (int, float)):
                    self.mlflow.log_metric(metric_name, metric_value)
            
            # Log experiment status
            self.mlflow.set_tag("status", result.status.value)
            self.mlflow.set_tag("success", result.success)
            
            if result.error:
                self.mlflow.set_tag("error", result.error)
            
            # Log artifacts
            if result.artifacts:
                for artifact_name, artifact_data in result.artifacts.items():
                    if hasattr(artifact_data, 'to_csv'):  # DataFrame
                        artifact_data.to_csv(f"{artifact_name}.csv")
                        self.mlflow.log_artifact(f"{artifact_name}.csv")
                    elif hasattr(artifact_data, 'fit'):  # Model
                        self.mlflow.sklearn.log_model(artifact_data, artifact_name)
            
            # End run
            self.mlflow.end_run()
            
            self.logger.info(f"Ended MLflow run for experiment: {experiment.name}")
            
        except Exception as e:
            self.logger.error(f"Failed to end MLflow run: {e}")
            # Ensure run is ended even if there's an error
            try:
                self.mlflow.end_run()
            except:
                pass
    
    def log_metric(self, experiment_name: str, metric_name: str, 
                  value: float, step: Optional[int] = None) -> None:
        """
        Log a metric value.
        
        Args:
            experiment_name: Name of the experiment
            metric_name: Name of the metric
            value: Metric value
            step: Optional step number
        """
        try:
            self.mlflow.log_metric(metric_name, value, step=step)
        except Exception as e:
            self.logger.warning(f"Failed to log metric to MLflow: {e}")
    
    def log_artifact(self, experiment_name: str, artifact_name: str, 
                    artifact: Any) -> None:
        """
        Log an artifact.
        
        Args:
            experiment_name: Name of the experiment
            artifact_name: Name of the artifact
            artifact: Artifact data
        """
        try:
            if hasattr(artifact, 'to_csv'):  # DataFrame
                artifact.to_csv(f"{artifact_name}.csv")
                self.mlflow.log_artifact(f"{artifact_name}.csv")
            elif hasattr(artifact, 'fit'):  # Model
                self.mlflow.sklearn.log_model(artifact, artifact_name)
            else:
                # Save as pickle
                import pickle
                with open(f"{artifact_name}.pkl", 'wb') as f:
                    pickle.dump(artifact, f)
                self.mlflow.log_artifact(f"{artifact_name}.pkl")
                
        except Exception as e:
            self.logger.warning(f"Failed to log artifact to MLflow: {e}")
    
    def get_experiment_history(self, experiment_name: Optional[str] = None) -> List[ExperimentResult]:
        """
        Get experiment history from MLflow.
        
        Args:
            experiment_name: Optional experiment name to filter by
            
        Returns:
            List of historical experiment results
        """
        try:
            runs = self.mlflow.search_runs(experiment_ids=[self.experiment_id])
            results = []
            
            for _, run in runs.iterrows():
                if experiment_name and run.get('tags.mlflow.runName') != experiment_name:
                    continue
                
                # Convert MLflow run to ExperimentResult
                result = ExperimentResult(
                    experiment_name=run.get('tags.mlflow.runName', 'unknown'),
                    status=ExperimentStatus(run.get('tags.status', 'unknown')),
                    start_time=pd.to_datetime(run['start_time']),
                    end_time=pd.to_datetime(run['end_time']) if run['end_time'] else None,
                    pipeline_result=None,
                    metrics={col.replace('metrics.', ''): run[col] 
                            for col in run.index if col.startswith('metrics.')},
                    artifacts={},
                    error=run.get('tags.error'),
                    metadata={}
                )
                
                results.append(result)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Failed to get experiment history from MLflow: {e}")
            return []


class WandBTracker(ExperimentTracker):
    """
    Weights & Biases experiment tracker.
    
    This tracker integrates with Weights & Biases for experiment tracking
    and visualization.
    """
    
    def __init__(self, project_name: str = "feature-selection",
                 entity: Optional[str] = None,
                 config: Optional[Dict[str, Any]] = None):
        try:
            import wandb
            self.wandb = wandb
        except ImportError:
            raise ImportError("wandb is required for WandBTracker. Install with: pip install wandb")
        
        self.project_name = project_name
        self.entity = entity
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        self.current_run = None
    
    def log_experiment_start(self, experiment: BaseExperiment) -> None:
        """
        Log the start of an experiment.
        
        Args:
            experiment: Experiment that started
        """
        try:
            # Initialize wandb run
            run_config = self.config.copy()
            
            # Add experiment metadata
            if hasattr(experiment, 'metadata_'):
                run_config.update(experiment.metadata_)
            
            # Add experiment config
            if hasattr(experiment, 'config'):
                run_config.update(experiment.config.__dict__)
            
            self.current_run = self.wandb.init(
                project=self.project_name,
                entity=self.entity,
                name=experiment.name,
                config=run_config,
                reinit=True
            )
            
            self.logger.info(f"Started W&B run for experiment: {experiment.name}")
            
        except Exception as e:
            self.logger.error(f"Failed to start W&B run: {e}")
    
    def log_experiment_end(self, experiment: BaseExperiment, 
                          result: ExperimentResult) -> None:
        """
        Log the end of an experiment.
        
        Args:
            experiment: Experiment that ended
            result: Experiment result
        """
        try:
            if self.current_run:
                # Log final metrics
                self.wandb.log(result.metrics)
                
                # Log experiment status
                self.wandb.log({
                    "status": result.status.value,
                    "success": result.success,
                    "duration_seconds": result.duration
                })
                
                if result.error:
                    self.wandb.log({"error": result.error})
                
                # Finish run
                self.wandb.finish()
                self.current_run = None
            
            self.logger.info(f"Ended W&B run for experiment: {experiment.name}")
            
        except Exception as e:
            self.logger.error(f"Failed to end W&B run: {e}")
    
    def log_metric(self, experiment_name: str, metric_name: str, 
                  value: float, step: Optional[int] = None) -> None:
        """
        Log a metric value.
        
        Args:
            experiment_name: Name of the experiment
            metric_name: Name of the metric
            value: Metric value
            step: Optional step number
        """
        try:
            if self.current_run:
                log_dict = {metric_name: value}
                if step is not None:
                    log_dict["step"] = step
                self.wandb.log(log_dict)
        except Exception as e:
            self.logger.warning(f"Failed to log metric to W&B: {e}")
    
    def log_artifact(self, experiment_name: str, artifact_name: str, 
                    artifact: Any) -> None:
        """
        Log an artifact.
        
        Args:
            experiment_name: Name of the experiment
            artifact_name: Name of the artifact
            artifact: Artifact data
        """
        try:
            if self.current_run:
                if hasattr(artifact, 'to_csv'):  # DataFrame
                    artifact.to_csv(f"{artifact_name}.csv")
                    self.wandb.save(f"{artifact_name}.csv")
                else:
                    # Save as pickle
                    import pickle
                    with open(f"{artifact_name}.pkl", 'wb') as f:
                        pickle.dump(artifact, f)
                    self.wandb.save(f"{artifact_name}.pkl")
                    
        except Exception as e:
            self.logger.warning(f"Failed to log artifact to W&B: {e}")
    
    def get_experiment_history(self, experiment_name: Optional[str] = None) -> List[ExperimentResult]:
        """
        Get experiment history from W&B.
        
        Args:
            experiment_name: Optional experiment name to filter by
            
        Returns:
            List of historical experiment results
        """
        try:
            api = self.wandb.Api()
            runs = api.runs(f"{self.entity}/{self.project_name}" if self.entity else self.project_name)
            
            results = []
            for run in runs:
                if experiment_name and run.name != experiment_name:
                    continue
                
                # Convert W&B run to ExperimentResult
                result = ExperimentResult(
                    experiment_name=run.name,
                    status=ExperimentStatus(run.state),
                    start_time=run.created_at,
                    end_time=run.updated_at,
                    pipeline_result=None,
                    metrics=run.summary,
                    artifacts={},
                    error=None,
                    metadata=run.config
                )
                
                results.append(result)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Failed to get experiment history from W&B: {e}")
            return [] 