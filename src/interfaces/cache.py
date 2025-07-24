"""
Cache interfaces for the feature selection system.

This module defines interfaces for caching and performance optimization.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import pandas as pd


class CacheStrategy(Enum):
    """Cache strategy types."""

    LRU = "lru"  # Least Recently Used
    LFU = "lfu"  # Least Frequently Used
    FIFO = "fifo"  # First In, First Out
    TTL = "ttl"  # Time To Live


@dataclass
class CacheEntry:
    """Cache entry with metadata."""

    key: str
    value: Any
    created_at: datetime
    last_accessed: datetime
    access_count: int
    size_bytes: Optional[int] = None
    metadata: Dict[str, Any] = None

    @property
    def age(self) -> timedelta:
        """Age of the cache entry."""
        return datetime.now() - self.created_at

    @property
    def time_since_access(self) -> timedelta:
        """Time since last access."""
        return datetime.now() - self.last_accessed


@dataclass
class CacheStats:
    """Cache statistics."""

    hits: int
    misses: int
    evictions: int
    size: int
    max_size: int
    memory_usage: Optional[int] = None

    @property
    def hit_rate(self) -> float:
        """Cache hit rate."""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    @property
    def miss_rate(self) -> float:
        """Cache miss rate."""
        return 1.0 - self.hit_rate


class CacheManager(ABC):
    """
    Abstract base class for cache managers.

    Cache managers handle storage and retrieval of cached data.
    """

    def __init__(
        self,
        max_size: int = 1000,
        max_memory: Optional[int] = None,
        strategy: CacheStrategy = CacheStrategy.LRU,
        ttl: Optional[timedelta] = None,
    ):
        self.max_size = max_size
        self.max_memory = max_memory
        self.strategy = strategy
        self.ttl = ttl
        self.stats = CacheStats(0, 0, 0, 0, max_size)

    @abstractmethod
    def get(self, key: str) -> Optional[Any]:
        """
        Get a value from the cache.

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found
        """
        pass

    @abstractmethod
    def put(self, key: str, value: Any, ttl: Optional[timedelta] = None) -> None:
        """
        Put a value in the cache.

        Args:
            key: Cache key
            value: Value to cache
            ttl: Time to live for this entry
        """
        pass

    @abstractmethod
    def remove(self, key: str) -> bool:
        """
        Remove a value from the cache.

        Args:
            key: Cache key

        Returns:
            True if removed, False if not found
        """
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all cache entries."""
        pass

    @abstractmethod
    def contains(self, key: str) -> bool:
        """
        Check if a key exists in the cache.

        Args:
            key: Cache key

        Returns:
            True if key exists, False otherwise
        """
        pass

    @abstractmethod
    def keys(self) -> List[str]:
        """
        Get all cache keys.

        Returns:
            List of cache keys
        """
        pass

    @abstractmethod
    def get_stats(self) -> CacheStats:
        """
        Get cache statistics.

        Returns:
            CacheStats object
        """
        pass

    @abstractmethod
    def evict_expired(self) -> int:
        """
        Evict expired entries.

        Returns:
            Number of entries evicted
        """
        pass


class DataFrameCache(CacheManager):
    """
    Cache manager specifically for pandas DataFrames.

    Provides optimized storage and retrieval for DataFrame objects.
    """

    @abstractmethod
    def get_dataframe(self, key: str) -> Optional[pd.DataFrame]:
        """
        Get a DataFrame from the cache.

        Args:
            key: Cache key

        Returns:
            Cached DataFrame or None if not found
        """
        pass

    @abstractmethod
    def put_dataframe(
        self, key: str, df: pd.DataFrame, compress: bool = True, ttl: Optional[timedelta] = None
    ) -> None:
        """
        Put a DataFrame in the cache.

        Args:
            key: Cache key
            df: DataFrame to cache
            compress: Whether to compress the DataFrame
            ttl: Time to live for this entry
        """
        pass

    @abstractmethod
    def get_dataframe_info(self, key: str) -> Optional[Dict[str, Any]]:
        """
        Get information about a cached DataFrame.

        Args:
            key: Cache key

        Returns:
            Dictionary with DataFrame metadata
        """
        pass


class TransformationCache(CacheManager):
    """
    Cache manager for transformation results.

    Caches the results of data transformations to avoid recomputation.
    """

    @abstractmethod
    def get_transformation_key(
        self, transformer_name: str, data_hash: str, params: Dict[str, Any]
    ) -> str:
        """
        Generate a cache key for a transformation.

        Args:
            transformer_name: Name of the transformer
            data_hash: Hash of the input data
            params: Transformation parameters

        Returns:
            Cache key for the transformation
        """
        pass

    @abstractmethod
    def cache_transformation(
        self, transformer_name: str, data_hash: str, params: Dict[str, Any], result: Any
    ) -> None:
        """
        Cache a transformation result.

        Args:
            transformer_name: Name of the transformer
            data_hash: Hash of the input data
            params: Transformation parameters
            result: Transformation result
        """
        pass

    @abstractmethod
    def get_cached_transformation(
        self, transformer_name: str, data_hash: str, params: Dict[str, Any]
    ) -> Optional[Any]:
        """
        Get a cached transformation result.

        Args:
            transformer_name: Name of the transformer
            data_hash: Hash of the input data
            params: Transformation parameters

        Returns:
            Cached transformation result or None
        """
        pass


class ModelCache(CacheManager):
    """
    Cache manager for trained models.

    Caches trained models to avoid retraining.
    """

    @abstractmethod
    def cache_model(
        self, model_name: str, model: Any, training_data_hash: str, params: Dict[str, Any]
    ) -> None:
        """
        Cache a trained model.

        Args:
            model_name: Name of the model
            model: Trained model object
            training_data_hash: Hash of the training data
            params: Model parameters
        """
        pass

    @abstractmethod
    def get_cached_model(
        self, model_name: str, training_data_hash: str, params: Dict[str, Any]
    ) -> Optional[Any]:
        """
        Get a cached trained model.

        Args:
            model_name: Name of the model
            training_data_hash: Hash of the training data
            params: Model parameters

        Returns:
            Cached model or None
        """
        pass

    @abstractmethod
    def invalidate_model_cache(self, model_name: str) -> int:
        """
        Invalidate all cached models for a specific model type.

        Args:
            model_name: Name of the model

        Returns:
            Number of entries invalidated
        """
        pass


class CacheDecorator:
    """
    Decorator for caching function results.

    Provides a simple way to add caching to functions.
    """

    def __init__(
        self,
        cache_manager: CacheManager,
        key_func: Optional[Callable] = None,
        ttl: Optional[timedelta] = None,
    ):
        self.cache_manager = cache_manager
        self.key_func = key_func or self._default_key_func
        self.ttl = ttl

    def __call__(self, func: Callable) -> Callable:
        """
        Decorate a function with caching.

        Args:
            func: Function to decorate

        Returns:
            Decorated function
        """

        def wrapper(*args, **kwargs):
            # Generate cache key
            cache_key = self.key_func(func.__name__, args, kwargs)

            # Try to get from cache
            cached_result = self.cache_manager.get(cache_key)
            if cached_result is not None:
                return cached_result

            # Execute function and cache result
            result = func(*args, **kwargs)
            self.cache_manager.put(cache_key, result, self.ttl)
            return result

        return wrapper

    def _default_key_func(self, func_name: str, args: Tuple, kwargs: Dict) -> str:
        """
        Default key generation function.

        Args:
            func_name: Name of the function
            args: Function arguments
            kwargs: Function keyword arguments

        Returns:
            Cache key
        """
        import hashlib
        import pickle

        # Create a hash of the function name and arguments
        key_data = (func_name, args, sorted(kwargs.items()))
        key_bytes = pickle.dumps(key_data)
        return hashlib.md5(key_bytes).hexdigest()
