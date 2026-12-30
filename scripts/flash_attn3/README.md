# Hopper video-flow training

These optimizations are opt-in. In the named training config, pass the following
arguments to the existing Pi0Config for four-camera BF16 video-flow training
with 384 text tokens, one KV head, head dimension 256, and three ordered
attention blocks (image/text, action, video).

```python
short_prompt_len=224,
cudnn_spatial_attention=True,
split_video_attention=True,
fa3_prefix_attention=True,
cache_prefix_gate=True,
```

The CPU loader checks the entire microbatch before transfer. If any valid token
is beyond slot 224, the batch keeps the original width. This does not change
tokenization, source frames, loss masks or sampler state. The two shapes can
compile separately. ViT uses cuDNN for unmasked spatial attention. Gemma
uses FlashAttention 3 for the three blocks in a joint training pass.
Valid queries in each block must see the same keys. Do not use this path for
arbitrary causal or per-query masks. Cached decoding and attention inspection
retain dense attention. The remat policy retains the named gated projection
and attention intermediates for backward.

## Native build

Use a fresh [flash-attn3-jax](https://github.com/kyutai-labs/flash-attn3-jax)
checkout at `4af680283658f467ced12a0811894a672e8d87d1` with the pinned
CUTLASS submodule `c6aeb9179c5f74a0fcdbd28527bf4b6ba8c60752`. The script
checks both revisions. Build outside the training source in a dedicated
preparation directory. Use a Python environment with JAX/jaxlib 0.5.3
and Torch headers, CUDA at /usr/local/cuda and a C++20 compiler.

```bash
bash scripts/flash_attn3/build.sh /absolute/path/to/python /absolute/path/to/flash-attn3-jax
```

The output is flash_api.so at the checkout root. Verify its SHA-256 against
_BINARY_SHA256 in src/openpi/models/attn_fa3.py and stage the approved
artifact at `$OPENPI_PREP_DIR/attn-native-1227/flash_api.so`. The launcher
must supply the absolute per-run preparation path. The native library is
excluded from Git. A different build needs its own reviewed digest and
numerical validation in an isolated checkout before use. Missing and
unrecognized binaries fail closed on the FA3 path.

## Checks

```bash
JAX_PLATFORMS=cpu python -m pytest -q src/openpi/data/prompt_padding_test.py src/openpi/models/hopper_attention_test.py
# Use an idle Hopper GPU with the verified library for the native comparison.
OPENPI_TEST_FA3=1 JAX_PLATFORMS=cuda python -m pytest -q src/openpi/models/hopper_attention_test.py
```

The CPU test checks fallback, parameter reuse and gradients. The GPU smoke test
compares a small three-block forward and backward pass with dense attention.
Run the full training comparison on identical inputs separately to measure
throughput and numerical differences. Verify the generated config after the
platform appends its entry and before starting or resuming a job.
