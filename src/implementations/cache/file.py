"""
File-based cache implementation for the feature selection system.

This module provides file-based caching with compression, automatic cleanup,
and specialized caching for transformation results.
"""

import gzip
import hashlib
import json
import os
import pickle
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.interfaces.base import TransformationResult
from src.interfaces.cache import CacheEntry, CacheManager, CacheStats, CacheStrategy


class FileCacheManager(CacheManager):
    """
    File-based cache manager with compression and automatic cleanup.

    This cache stores data as compressed pickle files on disk with
    automatic size management and cleanup capabilities.

    Parameters:
        cache_dir (str): Directory to store cache files.
        max_size_mb (int): Maximum cache size in MB.
        max_entries (int): Maximum number of cache entries.
        compression (bool): Whether to use gzip compression.
        cleanup_interval (int): Cleanup interval in seconds.

    Attributes:
        cache_dir (Path): Cache directory path.
        max_size_mb (int): Maximum cache size in MB.
        max_entries (int): Maximum number of entries.
        compression (bool): Whether compression is enabled.
        index_file (Path): Path to the cache index file.
        cache_index (Dict): In-memory cache index.
    """

    def __init__(
        self,
        cache_dir: str = ".cache",
        max_size_mb: int = 1000,
        max_entries: int = 10000,
        compression: bool = True,
        cleanup_interval: int = 3600,
    ):
        super().__init__(max_size=max_entries)
        self.cache_dir = Path(cache_dir)
        self.max_size_mb = max_size_mb
        self.max_entries = max_entries
        self.compression = compression
        self.cleanup_interval = cleanup_interval
        self.last_cleanup = time.time()

        # Create cache directory
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Index file for metadata
        self.index_file = self.cache_dir / "cache_index.json"
        self.cache_index: Dict[str, Dict] = {}

        # Load existing index
        self._load_index()

        # Perform cleanup if needed
        self._cleanup_if_needed()

    def _load_index(self) -> None:
        """Load cache index from disk."""
        if self.index_file.exists():
            try:
                with open(self.index_file, "r") as f:
                    self.cache_index = json.load(f)
            except (json.JSONDecodeError, FileNotFoundError):
                self.cache_index = {}

    def _save_index(self) -> None:
        """Save cache index to disk."""
        try:
            with open(self.index_file, "w") as f:
                json.dump(self.cache_index, f, indent=2, default=str)
        except Exception as e:
            print(f"Warning: Could not save cache index: {e}")

    def _get_file_path(self, key: str) -> Path:
        """Get file path for a cache key."""
        # Hash the key to create a valid filename
        key_hash = hashlib.md5(key.encode()).hexdigest()
        extension = ".pkl.gz" if self.compression else ".pkl"
        return self.cache_dir / f"{key_hash}{extension}"

    def _cleanup_if_needed(self) -> None:
        """Perform cleanup if interval has passed."""
        current_time = time.time()
        if current_time - self.last_cleanup > self.cleanup_interval:
            self._cleanup()
            self.last_cleanup = current_time

    def _cleanup(self) -> None:
        """Perform cache cleanup based on size and age."""
        # Remove expired entries
        expired_count = self.evict_expired()

        # Check size limits
        total_size = self._get_total_size()
        if total_size > self.max_size_mb * 1024 * 1024:
            self._evict_by_size()

        # Check entry count limits
        if len(self.cache_index) > self.max_entries:
            self._evict_by_count()

        # Save updated index
        self._save_index()

    def _get_total_size(self) -> int:
        """Get total cache size in bytes."""
        total_size = 0
        for key, metadata in self.cache_index.items():
            file_path = self._get_file_path(key)
            if file_path.exists():
                total_size += file_path.stat().st_size
            else:
                # File doesn't exist, remove from index
                del self.cache_index[key]
        return total_size

    def _evict_by_size(self) -> None:
        """Evict entries to stay within size limit."""
        # Sort by last access time (LRU)
        sorted_keys = sorted(
            self.cache_index.keys(), key=lambda k: self.cache_index[k].get("last_accessed", 0)
        )

        total_size = self._get_total_size()
        target_size = self.max_size_mb * 1024 * 1024 * 0.8  # 80% of max

        for key in sorted_keys:
            if total_size <= target_size:
                break

            file_path = self._get_file_path(key)
            if file_path.exists():
                file_size = file_path.stat().st_size
                file_path.unlink()
                total_size -= file_size
                self.stats.evictions += 1

            del self.cache_index[key]

    def _evict_by_count(self) -> None:
        """Evict entries to stay within count limit."""
        # Sort by last access time (LRU)
        sorted_keys = sorted(
            self.cache_index.keys(), key=lambda k: self.cache_index[k].get("last_accessed", 0)
        )

        entries_to_remove = len(self.cache_index) - int(self.max_entries * 0.8)

        for key in sorted_keys[:entries_to_remove]:
            file_path = self._get_file_path(key)
            if file_path.exists():
                file_path.unlink()
                self.stats.evictions += 1

            del self.cache_index[key]

    def get(self, key: str) -> Optional[Any]:
        """
        Get a value from the cache.

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found
        """
        self._cleanup_if_needed()

        if key not in self.cache_index:
            self.stats.misses += 1
            return None

        file_path = self._get_file_path(key)
        if not file_path.exists():
            # File doesn't exist, remove from index
            del self.cache_index[key]
            self.stats.misses += 1
            return None

        try:
            # Load data
            if self.compression:
                with gzip.open(file_path, "rb") as f:
                    data = pickle.load(f)
            else:
                with open(file_path, "rb") as f:
                    data = pickle.load(f)

            # Update access metadata
            self.cache_index[key]["last_accessed"] = time.time()
            self.cache_index[key]["access_count"] += 1

            self.stats.hits += 1
            return data

        except Exception as e:
            # File is corrupted, remove it
            file_path.unlink()
            del self.cache_index[key]
            self.stats.misses += 1
            return None

    def put(self, key: str, value: Any, ttl: Optional[timedelta] = None) -> None:
        """
        Put a value in the cache.

        Args:
            key: Cache key
            value: Value to cache
            ttl: Time to live for this entry
        """
        self._cleanup_if_needed()

        file_path = self._get_file_path(key)

        try:
            # Save data
            if self.compression:
                with gzip.open(file_path, "wb") as f:
                    pickle.dump(value, f)
            else:
                with open(file_path, "wb") as f:
                    pickle.dump(value, f)

            # Update index
            current_time = time.time()
            expires_at = None
            if ttl:
                expires_at = current_time + ttl.total_seconds()

            self.cache_index[key] = {
                "created_at": current_time,
                "last_accessed": current_time,
                "access_count": 0,
                "expires_at": expires_at,
                "size_bytes": file_path.stat().st_size,
            }

            self.stats.size = len(self.cache_index)

        except Exception as e:
            # Failed to save, clean up
            if file_path.exists():
                file_path.unlink()
            if key in self.cache_index:
                del self.cache_index[key]
            raise e

    def remove(self, key: str) -> bool:
        """
        Remove a value from the cache.

        Args:
            key: Cache key

        Returns:
            True if removed, False if not found
        """
        if key not in self.cache_index:
            return False

        file_path = self._get_file_path(key)
        if file_path.exists():
            file_path.unlink()

        del self.cache_index[key]
        self.stats.size = len(self.cache_index)
        return True

    def clear(self) -> None:
        """Clear all cache entries."""
        # Remove all files
        for file_path in self.cache_dir.glob("*.pkl*"):
            file_path.unlink()

        # Clear index
        self.cache_index.clear()

        # Reset stats
        self.stats.size = 0
        self.stats.evictions = 0

        # Save empty index
        self._save_index()

    def contains(self, key: str) -> bool:
        """
        Check if a key exists in the cache.

        Args:
            key: Cache key

        Returns:
            True if key exists, False otherwise
        """
        if key not in self.cache_index:
            return False

        file_path = self._get_file_path(key)
        return file_path.exists()

    def keys(self) -> List[str]:
        """
        Get all cache keys.

        Returns:
            List of cache keys
        """
        return list(self.cache_index.keys())

    def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary of cache statistics
        """
        total_size_bytes = self._get_total_size()
        return {
            "total_entries": len(self.cache_index),
            "total_size_mb": total_size_bytes / (1024 * 1024),
            "max_size_mb": self.max_size_mb,
            "max_entries": self.max_entries,
            "cache_dir": str(self.cache_dir),
            "compression_enabled": self.compression,
            "hits": self.stats.hits,
            "misses": self.stats.misses,
            "hit_rate": self.stats.hit_rate,
            "evictions": self.stats.evictions,
        }

    def evict_expired(self) -> int:
        """
        Evict expired entries.

        Returns:
            Number of entries evicted
        """
        current_time = time.time()
        expired_keys = []

        for key, metadata in self.cache_index.items():
            expires_at = metadata.get("expires_at")
            if expires_at and current_time > expires_at:
                expired_keys.append(key)

        # Remove expired entries
        for key in expired_keys:
            self.remove(key)
            self.stats.evictions += 1

        return len(expired_keys)


class TransformationResultCache:
    """
    Specialized cache for transformation results.

    This cache provides high-level methods for caching transformation results
    with automatic key generation based on data and parameters.

    Parameters:
        cache_manager (CacheManager): Underlying cache manager to use.

    Attributes:
        cache_manager: The underlying cache manager.
    """

    def __init__(self, cache_manager: CacheManager):
        self.cache_manager = cache_manager

    def hash_dataframe(self, df: pd.DataFrame) -> str:
        """
        Create a hash of a DataFrame for caching.

        Args:
            df: DataFrame to hash

        Returns:
            Hash string
        """
        # Create hash based on shape, columns, and sample of data
        hash_data = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "sample_hash": hashlib.md5(df.head(100).to_string().encode()).hexdigest(),
        }

        return hashlib.md5(json.dumps(hash_data, sort_keys=True).encode()).hexdigest()

    def hash_params(self, params: Dict[str, Any]) -> str:
        """
        Create a hash of parameters for caching.

        Args:
            params: Parameters to hash

        Returns:
            Hash string
        """
        # Convert to JSON string and hash
        return hashlib.md5(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()

    def get_cache_key(
        self, selector_name: str, X_hash: str, params_hash: str, y_hash: Optional[str] = None
    ) -> str:
        """
        Generate a cache key for a transformation.

        Args:
            selector_name: Name of the selector
            X_hash: Hash of input features
            params_hash: Hash of parameters
            y_hash: Hash of target (optional)

        Returns:
            Cache key string
        """
        key_parts = [selector_name, X_hash, params_hash]
        if y_hash:
            key_parts.append(y_hash)

        return "_".join(key_parts)

    def cache_result(
        self,
        selector_name: str,
        X_hash: str,
        params_hash: str,
        result: TransformationResult,
        y_hash: Optional[str] = None,
        ttl: Optional[timedelta] = None,
    ) -> bool:
        """
        Cache a transformation result.

        Args:
            selector_name: Name of the selector
            X_hash: Hash of input features
            params_hash: Hash of parameters
            result: Transformation result to cache
            y_hash: Hash of target (optional)
            ttl: Time to live for cache entry

        Returns:
            True if cached successfully, False otherwise
        """
        try:
            cache_key = self.get_cache_key(selector_name, X_hash, params_hash, y_hash)
            self.cache_manager.put(cache_key, result, ttl)
            return True
        except Exception as e:
            print(f"Warning: Could not cache result: {e}")
            return False

    def get_result(
        self, selector_name: str, X_hash: str, params_hash: str, y_hash: Optional[str] = None
    ) -> Optional[TransformationResult]:
        """
        Get a cached transformation result.

        Args:
            selector_name: Name of the selector
            X_hash: Hash of input features
            params_hash: Hash of parameters
            y_hash: Hash of target (optional)

        Returns:
            Cached transformation result or None if not found
        """
        cache_key = self.get_cache_key(selector_name, X_hash, params_hash, y_hash)
        return self.cache_manager.get(cache_key)

    def invalidate_selector(self, selector_name: str) -> int:
        """
        Invalidate all cached results for a selector.

        Args:
            selector_name: Name of the selector

        Returns:
            Number of entries invalidated
        """
        keys_to_remove = []
        for key in self.cache_manager.keys():
            if key.startswith(selector_name + "_"):
                keys_to_remove.append(key)

        for key in keys_to_remove:
            self.cache_manager.remove(key)

        return len(keys_to_remove)

    def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary of cache statistics
        """
        return self.cache_manager.get_stats()
