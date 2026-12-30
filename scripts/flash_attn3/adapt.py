import re
from pathlib import Path

for filename in ["flash.cpp", "flash_api.cpp"]:
    src = Path("csrc/flash_attn") / filename
    s = src.read_text()
    if filename == "flash_api.cpp":
        s = (
            s.replace("int32_t device, ", "")
            .replace("int32_t device,\n", "\n")
            .replace(".Ctx<ffi::DeviceOrdinal>()", "")
        )
    else:
        s, n = re.subn(
            r"(mha_\w+_impl\([^{};]*?)int32_t device,([^{};]*?\) \{)",
            r"\1\2\n  int32_t device; FFI_CUDA_CHECK(cudaGetDevice(&device));",
            s,
        )
        assert n == 4, n
        for msg in ["combine kernels", "FP16"]:
            s = s.replace(
                'FFI_CHECK(false) << "This flash attention build does not support '
                + msg
                + '.";',
                'throw std::invalid_argument("Unsupported ' + msg + '");',
            )
    Path(filename).write_text(s)
