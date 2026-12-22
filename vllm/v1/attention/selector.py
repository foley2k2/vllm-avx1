# Backport: real mamba/GDN attention backend selector.
#
# Upstream stub returned FlashAttentionBackend unconditionally, so GDN/mamba
# layers were never routed to their dedicated backends and the V1 hybrid
# metadata builders (e.g. GDNAttentionMetadataBuilder) were never invoked.
# This resolves the mamba_type string (e.g. "gdn_attention") through
# MAMBA_TYPE_TO_BACKEND_MAP -> MambaAttentionBackendEnum -> backend class,
# matching the pristine selector.get_mamba_attn_backend behavior.

from functools import cache
from typing import Union

from vllm.attention.backends.abstract import AttentionBackend
from vllm.v1.attention.backends.registry import (
    MAMBA_TYPE_TO_BACKEND_MAP,
    MambaAttentionBackendEnum,
)


def get_mamba_attn_backend(
    mamba_type: Union[str, MambaAttentionBackendEnum],
) -> type[AttentionBackend]:
    """Select which mamba/GDN attention backend to use and lazily import it."""
    return _cached_get_mamba_attn_backend(_resolve_mamba_type(mamba_type))


def _resolve_mamba_type(
    mamba_type: Union[str, MambaAttentionBackendEnum],
) -> MambaAttentionBackendEnum:
    if isinstance(mamba_type, MambaAttentionBackendEnum):
        return mamba_type
    # Map the model's mamba_type string (e.g. "gdn_attention") to the enum.
    member_name = MAMBA_TYPE_TO_BACKEND_MAP.get(mamba_type)
    if member_name is None:
        raise ValueError(
            f"Unknown mamba_type {mamba_type!r}; expected one of "
            f"{sorted(MAMBA_TYPE_TO_BACKEND_MAP)}"
        )
    return MambaAttentionBackendEnum[member_name]


@cache
def _cached_get_mamba_attn_backend(
    mamba_type: MambaAttentionBackendEnum,
) -> type[AttentionBackend]:
    assert isinstance(mamba_type, MambaAttentionBackendEnum)

    # Backport: VLLM_BATCH_INVARIANT is not defined in this tree; skip the
    # batch-invariance guard that upstream applies here.
    return mamba_type.get_class()