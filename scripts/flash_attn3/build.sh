#!/usr/bin/env bash
# Compile only the SM90a BF16 head-dim 256 kernels and matching JAX FFI.
set -euo pipefail
p=${1:?Usage: build.sh /absolute/path/to/python /absolute/path/to/fresh/flash-attn3-jax}
source_dir=${2:?Missing source checkout}
test "${p:0:1}" = / && test -x "$p" || exit 2
scripts=$(cd "$(dirname "$0")" && pwd)
cd "$source_dir"
test "$(git rev-parse HEAD)" = 4af680283658f467ced12a0811894a672e8d87d1
test "$(git -C csrc/cutlass rev-parse HEAD)" = c6aeb9179c5f74a0fcdbd28527bf4b6ba8c60752
test -z "$(git status --porcelain)" && test -z "$(git -C csrc/cutlass status --porcelain)" || exit 3
if compgen -G '*.o' >/dev/null || test -e flash_api.so; then
  echo "Build in a fresh checkout" >&2
  exit 4
fi
"$p" "$scripts/adapt.py"
export CUDA_HOME=/usr/local/cuda CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu
export PATH=$CUDA_HOME/bin:$PATH
py=$("$p" -c 'import sysconfig;print(sysconfig.get_path("include"))')
lib=$("$p" -c 'import jaxlib;print(jaxlib.__path__[0])')
flags=(-std=c++20 -I"$lib/include" -Icsrc/flash_attn -Icsrc/flash_attn/src -Icsrc/cutlass/include -Icsrc -I$CUDA_HOME/include -I$CUDA_HOME/include/cccl -DNDEBUG -DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED -DCUTLASS_ENABLE_GDC_FOR_SM90 -DCUTLASS_DEBUG_TRACE_LEVEL=0)
for a in DROPOUT ALIBI SM8x FP16 FP8 HDIM64 HDIM96 HDIM128 HDIM192 HDIMDIFF64 HDIMDIFF192 SPLIT PAGEDKV APPENDKV LOCAL SOFTCAP;do flags+=("-DFLASHATTENTION_DISABLE_$a=1");done
for file in csrc/flash_attn/src/instantiations/flash_{fwd,bwd}_hdim256_bf16_sm90.cu csrc/flash_attn/src/instantiations/flash_fwd_hdim256_bf16_packgqa_sm90.cu csrc/flash_attn/{src/flash_prepare_scheduler,fill_kernel}.cu;do
 obj=$(basename "$file").o; test ! -s "$obj" || continue
 echo "$(date) $obj"
 nvcc -O3 -arch=sm_90a --use_fast_math --expt-relaxed-constexpr --expt-extended-lambda -Xcompiler=-fPIC "${flags[@]}" -c "$file" -o "$obj"
done
for file in flash{,_api}.cpp;do
 echo "$(date) $file"
 g++ -fPIC -O2 "${flags[@]}" -I"$lib/../torch/include" -I"$py" -c "$file" -o "$(basename "$file").o"
done
g++ -shared -o flash_api.so *.o -L$CUDA_HOME/lib64 -Wl,-rpath,$CUDA_HOME/lib64 -lcudart
"$p" -c 'import flash_api; print(list(flash_api.get_ffi_registrations()))'
sha256sum flash_api.so
