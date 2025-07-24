"""
In-memory cache implementation for the feature selection system.

This module provides in-memory caching with LRU eviction policy.
"""

import sys
import time
from collections import OrderedDict as OrderedDictType
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, OrderedDict

from src.interfaces.cache import CacheEntry, CacheManager, CacheStats, CacheStrategy


class MemoryCache(CacheManager):
    """
    In-memory cache with LRU eviction policy.

    This cache stores data in memory with automatic eviction based on
    least recently used (LRU) policy and optional TTL.

    Parameters:
        max_size (int): Maximum number of entries to store.
        max_memory_mb (int): Maximum memory usage in MB.
        ttl (timedelta): Default time-to-live for entries.

    Attributes:
        max_size (int): Maximum number of entries.
        max_memory_mb (int): Maximum memory usage in MB.
        default_ttl (timedelta): Default TTL for entries.
        cache (OrderedDict): The cache storage.
        access_times (Dict): Access time tracking.
    """

    def __init__(
        self,
        max_size: int = 1000,
        max_memory_mb: Optional[int] = None,
        ttl: Optional[timedelta] = None,
    ):
        super().__init__(max_size=max_size, max_memory=max_memory_mb, ttl=ttl)
        self.max_memory_mb = max_memory_mb
        self.default_ttl = ttl

        # Use OrderedDict for LRU behavior
        self.cache: OrderedDictType[str, CacheEntry] = OrderedDict()
        self.current_memory_usage = 0

    def _get_object_size(self, obj: Any) -> int:
        """
        Estimate the size of an object in bytes.

        Args:
            obj: Object to measure

        Returns:
            Estimated size in bytes
        """
        return sys.getsizeof(obj)

    def _is_expired(self, entry: CacheEntry) -> bool:
        """
        Check if a cache entry is expired.

        Args:
            entry: Cache entry to check

        Returns:
            True if expired, False otherwise
        """
        if self.default_ttl is None:
            return False

        return entry.age > self.default_ttl

    def _evict_lru(self) -> None:
        """Evict least recently used entries."""
        while len(self.cache) > 0:
            # Remove oldest entry (first in OrderedDict)
            key, entry = self.cache.popitem(last=False)
            self.current_memory_usage -= entry.size_bytes or 0
            self.stats.evictions += 1

            # Check if we're within limits
            if len(self.cache) < self.max_size and (
                self.max_memory_mb is None
                or self.current_memory_usage < self.max_memory_mb * 1024 * 1024
            ):
                break

    def _evict_expired(self) -> int:
        """
        Evict expired entries.

        Returns:
            Number of entries evicted
        """
        if self.default_ttl is None:
            return 0

        expired_keys = []
        for key, entry in self.cache.items():
            if self._is_expired(entry):
                expired_keys.append(key)

        for key in expired_keys:
            entry = self.cache.pop(key)
            self.current_memory_usage -= entry.size_bytes or 0
            self.stats.evictions += 1

        return len(expired_keys)

    def get(self, key: str) -> Optional[Any]:
        """
        Get a value from the cache.

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found
        """
        # Clean up expired entries
        self._evict_expired()

        if key not in self.cache:
            self.stats.misses += 1
            return None

        entry = self.cache[key]

        # Check if expired
        if self._is_expired(entry):
            self.remove(key)
            self.stats.misses += 1
            return None

        # Update access time and move to end (most recently used)
        entry.last_accessed = datetime.now()
        entry.access_count += 1
        self.cache.move_to_end(key)

        self.stats.hits += 1
        return entry.value

    def put(self, key: str, value: Any, ttl: Optional[timedelta] = None) -> None:
        """
        Put a value in the cache.

        Args:
            key: Cache key
            value: Value to cache
            ttl: Time to live for this entry
        """
        # Clean up expired entries
        self._evict_expired()

        # Calculate size
        size_bytes = self._get_object_size(value)

        # Create cache entry
        now = datetime.now()
        entry = CacheEntry(
            key=key,
            value=value,
            created_at=now,
            last_accessed=now,
            access_count=0,
            size_bytes=size_bytes,
            metadata={"ttl": ttl or self.default_ttl},
        )

        # If key already exists, remove old entry
        if key in self.cache:
            old_entry = self.cache[key]
            self.current_memory_usage -= old_entry.size_bytes or 0

        # Add new entry
        self.cache[key] = entry
        self.current_memory_usage += size_bytes

        # Move to end (most recently used)
        self.cache.move_to_end(key)

        # Evict if necessary
        if len(self.cache) > self.max_size or (
            self.max_memory_mb is not None
            and self.current_memory_usage > self.max_memory_mb * 1024 * 1024
        ):
            self._evict_lru()

        # Update stats
        self.stats.size = len(self.cache)

    def remove(self, key: str) -> bool:
        """
        Remove a value from the cache.

        Args:
            key: Cache key

        Returns:
            True if removed, False if not found
        """
        if key not in self.cache:
            return False

        entry = self.cache.pop(key)
        self.current_memory_usage -= entry.size_bytes or 0
        self.stats.size = len(self.cache)
        return True

    def clear(self) -> None:
        """Clear all cache entries."""
        self.cache.clear()
        self.current_memory_usage = 0
        self.stats.size = 0
        self.stats.evictions = 0

    def contains(self, key: str) -> bool:
        """
        Check if a key exists in the cache.

        Args:
            key: Cache key

        Returns:
            True if key exists, False otherwise
        """
        if key not in self.cache:
            return False

        entry = self.cache[key]
        return not self._is_expired(entry)

    def keys(self) -> List[str]:
        """
        Get all cache keys.

        Returns:
            List of cache keys
        """
        # Clean up expired entries first
        self._evict_expired()
        return list(self.cache.keys())

    def get_stats(self) -> CacheStats:
        """
        Get cache statistics.

        Returns:
            CacheStats object
        """
        # Clean up expired entries first
        self._evict_expired()

        self.stats.size = len(self.cache)
        self.stats.memory_usage = self.current_memory_usage
        return self.stats

    def evict_expired(self) -> int:
        """
        Evict expired entries.

        Returns:
            Number of entries evicted
        """
        return self._evict_expired()

    def get_memory_usage(self) -> Dict[str, Any]:
        """
        Get detailed memory usage information.

        Returns:
            Dictionary with memory usage details
        """
        return {
            "current_usage_bytes": self.current_memory_usage,
            "current_usage_mb": self.current_memory_usage / (1024 * 1024),
            "max_usage_mb": self.max_memory_mb,
            "entries": len(self.cache),
            "average_entry_size": (
                self.current_memory_usage / len(self.cache) if len(self.cache) > 0 else 0
            ),
        }

    def get_entry_info(self, key: str) -> Optional[Dict[str, Any]]:
        """
        Get detailed information about a cache entry.

        Args:
            key: Cache key

        Returns:
            Dictionary with entry information or None if not found
        """
        if key not in self.cache:
            return None

        entry = self.cache[key]
        return {
            "key": entry.key,
            "created_at": entry.created_at,
            "last_accessed": entry.last_accessed,
            "access_count": entry.access_count,
            "size_bytes": entry.size_bytes,
            "age_seconds": entry.age.total_seconds(),
            "time_since_access_seconds": entry.time_since_access.total_seconds(),
            "is_expired": self._is_expired(entry),
            "metadata": entry.metadata,
        }


class LRUCache(MemoryCache):
    """
    Alias for MemoryCache with LRU eviction policy.

    This is a convenience class that provides the same functionality
    as MemoryCache but with a more descriptive name.
    """

    def __init__(
        self,
        max_size: int = 1000,
        max_memory_mb: Optional[int] = None,
        ttl: Optional[timedelta] = None,
    ):
        super().__init__(max_size=max_size, max_memory_mb=max_memory_mb, ttl=ttl)


class TTLCache(MemoryCache):
    """
    Time-to-live cache with automatic expiration.

    This cache automatically expires entries after a specified time period.
    """

    def __init__(
        self,
        max_size: int = 1000,
        ttl: timedelta = timedelta(hours=1),
        max_memory_mb: Optional[int] = None,
    ):
        super().__init__(max_size=max_size, max_memory_mb=max_memory_mb, ttl=ttl)

        # Override default TTL to be required
        if ttl is None:
            raise ValueError("TTL must be specified for TTLCache")
        self.default_ttl = ttl
