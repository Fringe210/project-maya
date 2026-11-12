# Upstream v1.1.61 integration

Integrated the published v1.1.61 tag into the Windows CUDA/HIP fork on 2026-11-12. The previous fork revision was
`848adb3` and the release commit is `f66a913c628c6672795088a56ad85de0efc827e4`.

The verified local ZIP contains the three model profiles, launch/build scripts and referenced GLM/MiniMax expert
profiles. Their SHA-256 hashes agree with the original files. The previous executable, DLL and build stamp are
available beside the archive.

| Profile | Preserved configuration |
| --- | --- |
| DeepSeek Maya-S | 524288 context, DSpark on, mmap-experts off, compact W7800 pool and exact conversation parking |
| GLM Maya-M | 262144 context, FP16 KV, MTP off, W7800 all-VRAM mode and HIP graphs |
| MiniMax Maya-S | 262144 context, int8 KV, 65536 resident positions, DSpark, compact W7800 pool and exact prefix slots |

## Conflict resolution

| File | Resolution and runtime effect |
| --- | --- |
| `CHANGELOG.md` | Keep the local integration history and the four upstream release entries. |
| `README.md` | Keep the upstream four-model list and describe the fork's architecture paths in the shared backend. |
| `src/core/glm_fast_path.cu` (3) | Keep local staging-only RAM sizing when all experts live on the GPUs. Use upstream MAYA names, require a nonempty native helper selection, and retain separate CUDA/HIP ordinals and the HIP restrictions on EXL3 and native async overlap. |
| `src/core/glm_mtp.cu` | Keep the local per-request draft limit and use the upstream trace variable name. |
| `src/core/glm_prefill.cu` (2) | Keep local all-VRAM lending and the GPU readback reader, with upstream MAYA option names. |
| `src/ds4/ds4_main.cpp` (2) | Keep the upstream projection capability INFO and default, emit READY once after local cache initialization, and apply the request's projection state before the local cache-count log. |
| `src/mm3/mm3_dspark.hpp` | Retain the local snapshot methods and upstream draft memory planning declaration. |
| `src/mm3/mm3_main.cpp` (3) | Keep both request parsers, initialize prefix slots and suffix lookup before one READY, and keep exact prefix restoration. A projection change invalidates live reuse. Save and load parked snapshots only for ordinary requests so a projected KV state cannot enter an ordinary conversation. |
| `src/program/generate.cpp` | Emit local HIP residency metadata and upstream projection capability independently before READY. |
| `tools/test_maya_hip.py` | Keep platform-specific PATH assertions and use upstream MAYA environment names. |

GLM's helper client uses MAYA names. Native startup aliases legacy names, and the standalone DLL reads MAYA first
with the old name as a fallback. The pack graph fixture accepts the same aliases. This preserves the helper's
checks, fallback, graph selection and DMA ownership. The DS4 #920 change selects the single-NVIDIA lane path
when the helper is off. The existing W7800 profile keeps its separate dispatch.

Other automatically merged runtime files include `CMakeLists.txt`, `maya.py`, `serve/server.py`,
`include/strata/core/glm_model.hpp`, `include/strata/core/remote_experts.hpp`,
`src/core/glm_fast_state.hpp`, `src/core/remote_experts.cpp`, `src/ds4/ds4_model.cu`, `src/ds4/ds4_model.hpp`,
`src/mm3/mm3_dspark.cu`, `src/mm3/mm3_model.cu`, `src/mm3/mm3_model.hpp` and `src/mm3/mm3_sample.hpp`.

## Build and verification

- CUDA 13.2 / sm_120 built the unified backend successfully.
- HIP 6.4 / gfx1100 built the shared helper successfully. The replacement DLL retains all previous export names across the three model ABIs.
- ZIP hashes, profile values, merge markers and Python syntax checked statically.
- Runtime checks and benchmarks await user authorization.
