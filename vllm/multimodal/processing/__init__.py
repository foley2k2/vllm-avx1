# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from .context import BaseProcessingInfo, InputProcessingContext
from .dummy_inputs import BaseDummyInputsBuilder, ProcessorInputs
from .processor import (
    BaseMultiModalProcessor,
    EncDecMultiModalProcessor,
    PromptIndexTargets,
    PromptInsertion,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)

__all__ = [
    "BaseProcessingInfo",
    "InputProcessingContext",
    "BaseDummyInputsBuilder",
    "ProcessorInputs",
    "BaseMultiModalProcessor",
    "EncDecMultiModalProcessor",
    "PromptUpdate",
    "PromptIndexTargets",
    "PromptUpdateDetails",
    "PromptInsertion",
    "PromptReplacement",
    "ProcessingCache",
]


class ProcessingCache:
    """Multimodal processing cache.

    Backport: concrete implementation replacing the minimal stub. Provides the
    ``get_lru_cache`` static method used by MirroredProcessingCache
    (vllm/v1/engine/mm_input_cache.py), ported from the real
    vllm/multimodal/processing.py ProcessingCache.get_lru_cache.
    """

    def is_cached(self, hashes: list[str]) -> list[bool]:
        """Check if items are cached. Returns all False (no caching)."""
        return [False] * len(hashes)

    def touch_sender_cache_item(self, item_hash: str) -> None:
        """Touch cache item. No-op for stub implementation."""
        pass

    def get_and_update_item(self, item, item_hash: str):
        """Get and update cache item. Returns item as-is (no caching)."""
        return item, []

    @staticmethod
    def get_lru_cache(capacity_gb: float, value_type=None, *, debug: bool = False):
        import sys
        from typing import Mapping, Union

        import torch

        from vllm.jsontree import json_map_leaves, json_reduce_leaves
        from vllm.utils import GiB_bytes, LRUCache

        from ..inputs import MultiModalKwargs, MultiModalKwargsItem

        def get_leaf_size(leaf: object) -> int:
            # MultiModalKwargs is not a subclass of dict
            if isinstance(leaf, MultiModalKwargs):
                return get_item_size(leaf.data)

            # MultiModalKwargsItem is not a subclass of dict
            if isinstance(leaf, MultiModalKwargsItem):
                leaf_data = {k: v.data for k, v in leaf.items()}
                return get_item_size(leaf_data)

            # sys.getsizeof doesn't work for tensors
            if isinstance(leaf, torch.Tensor):
                return leaf.nbytes

            return sys.getsizeof(leaf)

        def get_item_size(value) -> int:
            size = json_reduce_leaves(
                lambda a, b: a + b,
                json_map_leaves(get_leaf_size, value),
            )
            if debug:
                from vllm.logger import init_logger
                init_logger(__name__).debug(
                    "Calculated size of %s to be %.2f GiB",
                    type(value), size / GiB_bytes)
            return size

        return LRUCache(GiB_bytes * capacity_gb, getsizeof=get_item_size)

    def __init__(self, *args, **kwargs):
        pass

    def get(self, *args, **kwargs):
        return None

    def set(self, *args, **kwargs):
        pass

