# Version pins

| What | Value | Source |
|---|---|---|
| jaxlib | 0.12.1 | PyPI latest on 2026-12-09 (released 2026-11-18) |
| XLA | 97b8433b3ed82b78b742f751d2c7f510e5d78d25 | jax-ml/jax `MODULE.bazel` at tag `jax-v0.12.1` |
| rules_ml_toolchain | cd8176c0dd2ff1f2f8cf3fc8e098e2577d227235 | same |
| Bazel | 9.3.1 | jax `.bazelversion` |
| PJRT C API | 0.118 | `xla/pjrt/c/pjrt_c_api.h` at that commit |
| LLVM targets configured by XLA | AArch64, AMDGPU, ARM, NVPTX, PowerPC, RISCV, SystemZ, X86, SPIRV | `@xla//third_party/extensions:llvm.bzl` |

The plugin must be built against the exact XLA commit of the jaxlib release it
targets, as the CUDA plugin is. Re-pin by updating `MODULE.bazel` from JAX's
`MODULE.bazel` at the new release tag and refreshing the patches under
`third_party/`. Then regenerate the license notices of the statically linked
projects (`THIRD_PARTY_NOTICES`, from `third_party/notices_manifest.json`):
`scripts/gen_third_party_notices.py "$(bazel info output_base)/external" --update`
stops where a pinned project's license file moved or changed; update the
manifest's versions and paths there. It lists what the dylib contained at
the current pin; a dependency XLA adds has to be added by hand.
