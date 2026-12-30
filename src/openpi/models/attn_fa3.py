"""Hopper, BF16, D=256, non-causal. Caller supplies one key mask per query block."""

import hashlib
import importlib.util
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.shard_map import shard_map
from openpi.training import sharding

# Pin the native extension to the tested SM90a, CUDA and JAX FFI build.
_BINARY_SHA256 = "db2ce9ea5a71bc8faaa07caaf4a617ec7a2078c89c3fc051d40407e3eceb1f1b"


def _register():
    root = os.environ.get("OPENPI_PREP_DIR")
    if not root or not Path(root).is_absolute():
        raise ImportError(
            "Set OPENPI_PREP_DIR to the absolute run preparation directory"
        )
    binary = Path(root) / "attn-native-1227" / "flash_api.so"
    if (
        not binary.is_file()
        or hashlib.sha256(binary.read_bytes()).hexdigest() != _BINARY_SHA256
    ):
        raise ImportError(f"FA3 extension missing or digest mismatch at {binary}")
    spec = importlib.util.spec_from_file_location("flash_api", binary)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load FA3 extension at {binary}")
    extension = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extension)
    registrations = extension.get_ffi_registrations()
    for name in ("flash_mha_fwd", "flash_mha_bwd"):
        jax.ffi.register_ffi_target("eii_" + name, registrations[name], platform="CUDA")
    return extension


_extension = _register()
S = jax.ShapeDtypeStruct


def _ff(q, k, v, lens):
    b, t, h, d = q.shape
    s = k.shape[1]
    assert (
        q.dtype == k.dtype == v.dtype == jnp.bfloat16 and d == 256 and k.shape[2] == 1
    )
    z = jnp.zeros((0,), q.dtype)
    zi = jnp.zeros((0,), jnp.int32)
    zf = jnp.zeros((0,), jnp.float32)
    cq = jnp.arange(b + 1, dtype=jnp.int32) * t
    ck = jnp.arange(b + 1, dtype=jnp.int32) * s
    q, k, v = [x.reshape(-1, *x.shape[-2:]) for x in (q, k, v)]
    outputs = [
        S(q.shape, q.dtype),
        S((h, b * t), jnp.float32),
        S((1, 1, 1, 1), jnp.float32),
        S((1, 1, 1), jnp.float32),
    ]
    o, lse, _, _ = jax.ffi.ffi_call("eii_flash_mha_fwd", outputs)(
        q,
        k,
        v,
        z,
        z,
        z,
        cq,
        ck,
        zi,
        zi,
        lens,
        zi,
        zi,
        zi,
        z,
        z,
        zi,
        zf,
        zf,
        zf,
        zi,
        max_seqlen_q=np.int64(t),
        max_seqlen_q_has_value=True,
        max_seqlen_k=np.int64(s),
        max_seqlen_k_has_value=True,
        softmax_scale_val=np.float64(1.0),
        softmax_scale_has_value=True,
        pack_gqa_val=True,
        pack_gqa_has_value=True,
        is_causal=False,
        window_size_left=np.int64(-1),
        window_size_right=np.int64(-1),
        attention_chunk=np.int64(0),
        softcap=np.float64(0.0),
        is_rotary_interleaved=False,
        num_splits=np.int64(1),
        sm_margin=np.int64(0),
    )
    return o.reshape(b, t, h, d), (q, k, v, cq, ck, lens, o, lse)


def _fb(res, dx):
    q, k, v, cq, ck, lens, o, lse = res
    b, t, h, d = dx.shape
    s = k.shape[0] // b
    aux = S((h, ((b * t + b * 128 + 127) // 128) * 128), jnp.float32)
    outputs = [S(x.shape, x.dtype) for x in (q, k, v)] + [aux, aux]
    dq, dk, dv, _, _ = jax.ffi.ffi_call("eii_flash_mha_bwd", outputs)(
        dx.reshape(q.shape),
        q,
        k,
        v,
        o,
        lse,
        cq,
        ck,
        jnp.zeros((0,), jnp.int32),
        lens,
        max_seqlen_q_val=np.int64(t),
        max_seqlen_q_has_value=True,
        max_seqlen_k_val=np.int64(s),
        max_seqlen_k_has_value=True,
        softmax_scale_val=np.float64(1.0),
        softmax_scale_has_value=True,
        is_causal=False,
        window_size_left=np.int64(-1),
        window_size_right=np.int64(-1),
        softcap=np.float64(0.0),
        deterministic=False,
        sm_margin=np.int64(0),
    )
    active = jnp.arange(s)[None, :, None, None] < lens[:, None, None, None]
    return (
        dq.reshape(dx.shape),
        jnp.where(active, dk.reshape(b, s, -1, d), 0),
        jnp.where(active, dv.reshape(b, s, -1, d), 0),
        None,
    )


@jax.custom_vjp
def packed(q, k, v, lens):
    return _ff(q, k, v, lens)[0]


packed.defvjp(_ff, _fb)


def _local(q, k, v, key):
    # Retain the fixed stride of each sequence, moving masked keys to the end.
    order = jnp.argsort(~key, axis=-1, stable=True)
    counts = jnp.maximum(key.sum(axis=-1, dtype=jnp.int32), 1)
    ix = jnp.arange(q.shape[0])[:, None]
    return packed(q, k[ix, order], v[ix, order], counts)


def attention(q, k, v, mask):
    mesh = sharding._MeshState.active_mesh
    key = mask[:, 0].any(axis=1)
    if mesh is None:
        return _local(q, k, v, key)
    ps = jax.sharding.PartitionSpec(sharding.DATA_AXIS)
    return shard_map(
        _local, mesh=mesh, in_specs=(ps, ps, ps, ps), out_specs=ps, check_rep=False
    )(q, k, v, key)
