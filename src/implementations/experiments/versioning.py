"""
Experiment versioning and artifact management implementations.

This module provides tools for versioning experiments and managing
artifacts for reproducibility and collaboration.
"""

import hashlib
import json
import logging
import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.interfaces.experiment import ExperimentResult


class ExperimentVersionManager:
    """
    Experiment version manager for reproducibility.
    
    This class manages experiment versions, tracks changes,
    and ensures reproducibility across experiment runs.
    """
    
    def __init__(self, base_path: str = "experiment_versions"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        
        # Create version tracking files
        self.versions_file = self.base_path / "versions.json"
        self.versions_data = self._load_versions()
    
    def _load_versions(self) -> Dict[str, Any]:
        """Load version data from file."""
        if self.versions_file.exists():
            try:
                with open(self.versions_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                self.logger.warning(f"Failed to load versions file: {e}")
        
        return {"experiments": {}, "next_version": 1}
    
    def _save_versions(self) -> None:
        """Save version data to file."""
        try:
            with open(self.versions_file, 'w') as f:
                json.dump(self.versions_data, f, indent=2, default=str)
        except Exception as e:
            self.logger.error(f"Failed to save versions file: {e}")
    
    def create_version(self, experiment_name: str, config: Dict[str, Any],
                      code_snapshot: Optional[str] = None,
                      dependencies: Optional[Dict[str, str]] = None) -> str:
        """
        Create a new experiment version.
        
        Args:
            experiment_name: Name of the experiment
            config: Experiment configuration
            code_snapshot: Optional code snapshot hash
            dependencies: Optional dependency versions
            
        Returns:
            Version ID string
        """
        version_id = f"v{self.versions_data['next_version']:04d}"
        
        # Create version directory
        version_dir = self.base_path / experiment_name / version_id
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Create version metadata
        version_data = {
            "version_id": version_id,
            "experiment_name": experiment_name,
            "created_at": datetime.now().isoformat(),
            "config": config,
            "config_hash": self._hash_config(config),
            "code_snapshot": code_snapshot,
            "dependencies": dependencies or {},
            "status": "created"
        }
        
        # Save version config
        config_file = version_dir / "config.json"
        with open(config_file, 'w') as f:
            json.dump(version_data, f, indent=2, default=str)
        
        # Update versions tracking
        if experiment_name not in self.versions_data["experiments"]:
            self.versions_data["experiments"][experiment_name] = []
        
        self.versions_data["experiments"][experiment_name].append(version_data)
        self.versions_data["next_version"] += 1
        
        self._save_versions()
        
        self.logger.info(f"Created experiment version: {experiment_name}/{version_id}")
        return version_id
    
    def _hash_config(self, config: Dict[str, Any]) -> str:
        """Create hash of configuration for change detection."""
        config_str = json.dumps(config, sort_keys=True, default=str)
        return hashlib.md5(config_str.encode()).hexdigest()
    
    def get_version(self, experiment_name: str, version_id: str) -> Optional[Dict[str, Any]]:
        """
        Get version information.
        
        Args:
            experiment_name: Name of the experiment
            version_id: Version ID
            
        Returns:
            Version data or None if not found
        """
        if experiment_name not in self.versions_data["experiments"]:
            return None
        
        for version in self.versions_data["experiments"][experiment_name]:
            if version["version_id"] == version_id:
                return version
        
        return None
    
    def list_versions(self, experiment_name: str) -> List[Dict[str, Any]]:
        """
        List all versions of an experiment.
        
        Args:
            experiment_name: Name of the experiment
            
        Returns:
            List of version data
        """
        if experiment_name not in self.versions_data["experiments"]:
            return []
        
        return self.versions_data["experiments"][experiment_name]
    
    def find_similar_versions(self, experiment_name: str, config: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Find versions with similar configurations.
        
        Args:
            experiment_name: Name of the experiment
            config: Configuration to compare against
            
        Returns:
            List of similar versions
        """
        config_hash = self._hash_config(config)
        versions = self.list_versions(experiment_name)
        
        similar_versions = []
        for version in versions:
            if version["config_hash"] == config_hash:
                similar_versions.append(version)
        
        return similar_versions
    
    def update_version_result(self, experiment_name: str, version_id: str,
                             result: ExperimentResult) -> None:
        """
        Update version with experiment result.
        
        Args:
            experiment_name: Name of the experiment
            version_id: Version ID
            result: Experiment result
        """
        version = self.get_version(experiment_name, version_id)
        if not version:
            self.logger.error(f"Version not found: {experiment_name}/{version_id}")
            return
        
        # Update version data
        version["status"] = "completed" if result.success else "failed"
        version["completed_at"] = datetime.now().isoformat()
        version["result_summary"] = {
            "success": result.success,
            "duration": result.duration,
            "metrics": result.metrics,
            "error": result.error
        }
        
        # Save updated version
        version_dir = self.base_path / experiment_name / version_id
        config_file = version_dir / "config.json"
        with open(config_file, 'w') as f:
            json.dump(version, f, indent=2, default=str)
        
        # Update versions tracking
        for exp_versions in self.versions_data["experiments"][experiment_name]:
            if exp_versions["version_id"] == version_id:
                exp_versions.update(version)
                break
        
        self._save_versions()
        
        self.logger.info(f"Updated version result: {experiment_name}/{version_id}")
    
    def compare_versions(self, experiment_name: str, version_id1: str, version_id2: str) -> Dict[str, Any]:
        """
        Compare two experiment versions.
        
        Args:
            experiment_name: Name of the experiment
            version_id1: First version ID
            version_id2: Second version ID
            
        Returns:
            Comparison results
        """
        version1 = self.get_version(experiment_name, version_id1)
        version2 = self.get_version(experiment_name, version_id2)
        
        if not version1 or not version2:
            return {"error": "One or both versions not found"}
        
        comparison = {
            "version1": version_id1,
            "version2": version_id2,
            "config_changes": self._compare_configs(version1["config"], version2["config"]),
            "dependency_changes": self._compare_dependencies(
                version1.get("dependencies", {}), 
                version2.get("dependencies", {})
            ),
            "performance_comparison": self._compare_performance(
                version1.get("result_summary", {}), 
                version2.get("result_summary", {})
            )
        }
        
        return comparison
    
    def _compare_configs(self, config1: Dict[str, Any], config2: Dict[str, Any]) -> Dict[str, Any]:
        """Compare two configurations."""
        changes = {
            "added": {},
            "removed": {},
            "modified": {}
        }
        
        all_keys = set(config1.keys()) | set(config2.keys())
        
        for key in all_keys:
            if key in config1 and key not in config2:
                changes["removed"][key] = config1[key]
            elif key not in config1 and key in config2:
                changes["added"][key] = config2[key]
            elif config1[key] != config2[key]:
                changes["modified"][key] = {
                    "old": config1[key],
                    "new": config2[key]
                }
        
        return changes
    
    def _compare_dependencies(self, deps1: Dict[str, str], deps2: Dict[str, str]) -> Dict[str, Any]:
        """Compare two dependency sets."""
        return self._compare_configs(deps1, deps2)
    
    def _compare_performance(self, result1: Dict[str, Any], result2: Dict[str, Any]) -> Dict[str, Any]:
        """Compare performance between two results."""
        if not result1 or not result2:
            return {"error": "Missing result data"}
        
        comparison = {
            "success_change": result2.get("success", False) - result1.get("success", False),
            "duration_change": (result2.get("duration", 0) or 0) - (result1.get("duration", 0) or 0),
            "metric_changes": {}
        }
        
        metrics1 = result1.get("metrics", {})
        metrics2 = result2.get("metrics", {})
        
        all_metrics = set(metrics1.keys()) | set(metrics2.keys())
        
        for metric in all_metrics:
            if metric in metrics1 and metric in metrics2:
                comparison["metric_changes"][metric] = {
                    "old": metrics1[metric],
                    "new": metrics2[metric],
                    "change": metrics2[metric] - metrics1[metric],
                    "percent_change": ((metrics2[metric] - metrics1[metric]) / metrics1[metric] * 100) if metrics1[metric] != 0 else 0
                }
        
        return comparison


class ArtifactManager:
    """
    Artifact manager for experiment outputs.
    
    This class manages experiment artifacts including models,
    data files, plots, and other outputs.
    """
    
    def __init__(self, base_path: str = "experiment_artifacts"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        
        # Create artifact index
        self.index_file = self.base_path / "artifact_index.json"
        self.index_data = self._load_index()
    
    def _load_index(self) -> Dict[str, Any]:
        """Load artifact index from file."""
        if self.index_file.exists():
            try:
                with open(self.index_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                self.logger.warning(f"Failed to load artifact index: {e}")
        
        return {"artifacts": {}}
    
    def _save_index(self) -> None:
        """Save artifact index to file."""
        try:
            with open(self.index_file, 'w') as f:
                json.dump(self.index_data, f, indent=2, default=str)
        except Exception as e:
            self.logger.error(f"Failed to save artifact index: {e}")
    
    def store_artifact(self, experiment_name: str, version_id: str,
                      artifact_name: str, artifact_data: Any,
                      artifact_type: str = "unknown",
                      metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Store an experiment artifact.
        
        Args:
            experiment_name: Name of the experiment
            version_id: Version ID
            artifact_name: Name of the artifact
            artifact_data: Artifact data
            artifact_type: Type of artifact
            metadata: Optional metadata
            
        Returns:
            Artifact ID
        """
        # Create artifact directory
        artifact_dir = self.base_path / experiment_name / version_id
        artifact_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate artifact ID
        artifact_id = f"{experiment_name}_{version_id}_{artifact_name}"
        
        # Store artifact based on type
        artifact_path = self._store_artifact_data(artifact_dir, artifact_name, artifact_data, artifact_type)
        
        # Create artifact metadata
        artifact_metadata = {
            "artifact_id": artifact_id,
            "experiment_name": experiment_name,
            "version_id": version_id,
            "artifact_name": artifact_name,
            "artifact_type": artifact_type,
            "created_at": datetime.now().isoformat(),
            "file_path": str(artifact_path),
            "file_size": artifact_path.stat().st_size if artifact_path.exists() else 0,
            "metadata": metadata or {}
        }
        
        # Update index
        self.index_data["artifacts"][artifact_id] = artifact_metadata
        self._save_index()
        
        self.logger.info(f"Stored artifact: {artifact_id}")
        return artifact_id
    
    def _store_artifact_data(self, artifact_dir: Path, artifact_name: str,
                           artifact_data: Any, artifact_type: str) -> Path:
        """Store artifact data to file."""
        if artifact_type == "model":
            # Store model using pickle
            artifact_path = artifact_dir / f"{artifact_name}.pkl"
            with open(artifact_path, 'wb') as f:
                pickle.dump(artifact_data, f)
        
        elif artifact_type == "dataframe":
            # Store DataFrame as CSV
            artifact_path = artifact_dir / f"{artifact_name}.csv"
            artifact_data.to_csv(artifact_path, index=False)
        
        elif artifact_type == "plot":
            # Store plot as PNG
            artifact_path = artifact_dir / f"{artifact_name}.png"
            if hasattr(artifact_data, 'savefig'):
                artifact_data.savefig(artifact_path, dpi=300, bbox_inches='tight')
            else:
                # Assume it's a matplotlib figure
                import matplotlib.pyplot as plt
                plt.figure(artifact_data.number)
                plt.savefig(artifact_path, dpi=300, bbox_inches='tight')
        
        elif artifact_type == "json":
            # Store JSON data
            artifact_path = artifact_dir / f"{artifact_name}.json"
            with open(artifact_path, 'w') as f:
                json.dump(artifact_data, f, indent=2, default=str)
        
        elif artifact_type == "text":
            # Store text data
            artifact_path = artifact_dir / f"{artifact_name}.txt"
            with open(artifact_path, 'w') as f:
                f.write(str(artifact_data))
        
        else:
            # Default: store as pickle
            artifact_path = artifact_dir / f"{artifact_name}.pkl"
            with open(artifact_path, 'wb') as f:
                pickle.dump(artifact_data, f)
        
        return artifact_path
    
    def load_artifact(self, artifact_id: str) -> Any:
        """
        Load an artifact by ID.
        
        Args:
            artifact_id: Artifact ID
            
        Returns:
            Artifact data
        """
        if artifact_id not in self.index_data["artifacts"]:
            raise ValueError(f"Artifact not found: {artifact_id}")
        
        artifact_metadata = self.index_data["artifacts"][artifact_id]
        artifact_path = Path(artifact_metadata["file_path"])
        artifact_type = artifact_metadata["artifact_type"]
        
        if not artifact_path.exists():
            raise FileNotFoundError(f"Artifact file not found: {artifact_path}")
        
        # Load artifact based on type
        if artifact_type == "model":
            with open(artifact_path, 'rb') as f:
                return pickle.load(f)
        
        elif artifact_type == "dataframe":
            return pd.read_csv(artifact_path)
        
        elif artifact_type == "json":
            with open(artifact_path, 'r') as f:
                return json.load(f)
        
        elif artifact_type == "text":
            with open(artifact_path, 'r') as f:
                return f.read()
        
        else:
            # Default: load as pickle
            with open(artifact_path, 'rb') as f:
                return pickle.load(f)
    
    def list_artifacts(self, experiment_name: Optional[str] = None,
                      version_id: Optional[str] = None,
                      artifact_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        List artifacts with optional filtering.
        
        Args:
            experiment_name: Optional experiment name filter
            version_id: Optional version ID filter
            artifact_type: Optional artifact type filter
            
        Returns:
            List of artifact metadata
        """
        artifacts = []
        
        for artifact_id, metadata in self.index_data["artifacts"].items():
            # Apply filters
            if experiment_name and metadata["experiment_name"] != experiment_name:
                continue
            if version_id and metadata["version_id"] != version_id:
                continue
            if artifact_type and metadata["artifact_type"] != artifact_type:
                continue
            
            artifacts.append(metadata)
        
        return artifacts
    
    def delete_artifact(self, artifact_id: str) -> None:
        """
        Delete an artifact.
        
        Args:
            artifact_id: Artifact ID
        """
        if artifact_id not in self.index_data["artifacts"]:
            raise ValueError(f"Artifact not found: {artifact_id}")
        
        artifact_metadata = self.index_data["artifacts"][artifact_id]
        artifact_path = Path(artifact_metadata["file_path"])
        
        # Delete file if it exists
        if artifact_path.exists():
            artifact_path.unlink()
        
        # Remove from index
        del self.index_data["artifacts"][artifact_id]
        self._save_index()
        
        self.logger.info(f"Deleted artifact: {artifact_id}")
    
    def cleanup_version(self, experiment_name: str, version_id: str) -> None:
        """
        Clean up all artifacts for a specific version.
        
        Args:
            experiment_name: Name of the experiment
            version_id: Version ID
        """
        artifacts = self.list_artifacts(experiment_name, version_id)
        
        for artifact in artifacts:
            self.delete_artifact(artifact["artifact_id"])
        
        # Remove version directory if empty
        version_dir = self.base_path / experiment_name / version_id
        if version_dir.exists():
            try:
                version_dir.rmdir()
            except OSError:
                pass  # Directory not empty
        
        self.logger.info(f"Cleaned up artifacts for version: {experiment_name}/{version_id}")
    
    def get_artifact_summary(self) -> Dict[str, Any]:
        """
        Get summary of all artifacts.
        
        Returns:
            Summary statistics
        """
        artifacts = list(self.index_data["artifacts"].values())
        
        if not artifacts:
            return {"total_artifacts": 0}
        
        # Calculate statistics
        total_size = sum(artifact["file_size"] for artifact in artifacts)
        type_counts = {}
        experiment_counts = {}
        
        for artifact in artifacts:
            artifact_type = artifact["artifact_type"]
            experiment_name = artifact["experiment_name"]
            
            type_counts[artifact_type] = type_counts.get(artifact_type, 0) + 1
            experiment_counts[experiment_name] = experiment_counts.get(experiment_name, 0) + 1
        
        summary = {
            "total_artifacts": len(artifacts),
            "total_size_bytes": total_size,
            "total_size_mb": total_size / (1024 * 1024),
            "artifact_types": type_counts,
            "experiments": experiment_counts,
            "oldest_artifact": min(artifacts, key=lambda x: x["created_at"])["created_at"],
            "newest_artifact": max(artifacts, key=lambda x: x["created_at"])["created_at"]
        }
        
        return summary 