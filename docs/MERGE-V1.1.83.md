# Upstream v1.1.83 integration

Integration started on 2026-11-27 from fork revision `bd0296d1`; upstream tag v1.1.83 resolves to
`6382132eddd7cad0b448d7343aeac86e49215bde`. This merge includes releases v1.1.62 through v1.1.83.

The verified ZIP of the previous configuration is in
`bench/results/merge-v1.1.83-2026-11-27-224032/configuration-before-v1.1.83.zip` (local, not published).
It includes all three profiles, the launch/build scripts and both expert profiles, with a SHA-256 manifest.
The previous backend, both installed helper DLL copies and CUDA build stamp are saved beside it.

## Preserved local configuration

| Profile | Preserved settings |
| --- | --- |
| DeepSeek Maya-S | 524288 context, DSpark on, mmap-experts off, compact 40 GB AMD pool, exact conversation parking |
| GLM Maya-M | 262144 context, FP16 KV streaming, MTP off, HIP graphs, all-VRAM experts and bounded host staging |
| MiniMax Maya-S | 262144 context, int8 KV, 65536 resident positions, DSpark, compact AMD pool, 24 GiB RAM conversation-cache budget |

The three JSON profiles and both expert-profile binaries remain byte-identical to the backup.
Primary NVIDIA GLM graph opt-ins remain absent from the profile; this merge does not enable them.
No approximate KV splice, resident-only routing or new lossy routing policy is enabled.
The common `maya-backend` still dispatches DeepSeek, GLM/Qwen and MiniMax; upstream's new standalone
Hy4, Inkling and Ling engines retain their own upstream targets.

## Conflict decisions and effects

Each textual conflict was read with its surrounding code. Independent statements were combined; entry points,
protocol output and initialization were not concatenated blindly.

| File / conflicts | Resolution and expected runtime effect |
| --- | --- |
| `.gitignore` | Keep both sets: private DS4 conversations/migration helpers remain ignored; upstream's machine-specific calibration, golden and nightly outputs are ignored too. No inference effect. |
| `CHANGELOG.md` | Retain the fork's full integration history and all upstream release notes, with one new integration entry. Documentation only. |
| `CMakeLists.txt` | Use the upstream project comment and rename the local helper/build references to `MAYA_*`, `_maya_*` and `maya_kernels*`. Keep the unified target, separate helper targets and optional local regression targets. These select the same local binaries under the renamed upstream build. |
| `README.md` (2) | Keep upstream's expanded model overview and six-column benchmark table; insert the existing Fringe CUDA/HIP result once with a separate release column. No new performance measurement is claimed. |
| `cmake/hip_backend.cmake` | Keep upstream's renamed runtime, architecture and contraction definitions; retain the local rocWMMA include directory so HIP 6.4 can build the helper kernels. |
| `include/maya/core/glm_hip_helper.h` (rename/location) | Accept its move into `include/maya/core`; keep the C ABI unchanged and update the client's include. The CUDA process still loads the separate HIP DLL. |
| `include/strata/core/remote_experts.hpp` (modify/delete) | Remove the obsolete path and merge its HIP state/methods into upstream's `include/maya/core/remote_experts.hpp`. Keep upstream's process-link, window and prefill APIs. The constructor remains out of line so the DLL client's private type can stay incomplete in this header. |
| `include/maya/core/glm_model.hpp` | Keep the per-request `draft_limit` parameter and migrate both sampler argument types to `maya::kernels`. Per-request MTP limits remain available without changing the profile. |
| `include/maya/hip_compat/cublas_v2.h` | Retain the version-dependent workspace setter: hipBLAS 3 uses its setter, hipBLAS 2 uses the no-op because it manages its own workspace. Keep the local HIPBLAS_V2 ABI selection and upstream's additional BLAS aliases. |
| `maya.py` (3) | Keep the shared executable mapping for the original three CUDA engines; retain new upstream helper/Ling/Hy4/Inkling targets. Merge `also` support into the compiler, deduplicating the three family targets into `maya-backend`. Refresh recognizes the common binary and all new standalone targets. A rebuild still compiles the existing profiles' common backend. |
| `serve/test_dashboard.py` | Keep both the CUDA/HIP ordinal-collision fixture and upstream's Hy4 tensor-parallel accounting fixture as separate methods. Neither runs during this integration. |
| `serve/web/monitor.js` (3) | Keep upstream's safe missing-telemetry defaults and Hy4 display branches, plus local helper recognition, AMD residency labels and helper-slot fallback. Close upstream's conditional HTML template correctly. Metrics still distinguish HIP 0 from CUDA 0. |
| `src/core/glm_fast_path.cu` (4) | Keep upstream's early slot-bounce allocation before helper setup and the local HIP/native selection checks. Use the link sentinel only for the upstream process helper; keep the local one-trunk, native-GGUF and no-native-overlap restrictions for the DLL. Preserve the AMD-backed adaptive tail cache, its DMA fences and bounded admission, followed by upstream's Windows copy-stream submission query. Existing local GPU duplicates retain their permanent AMD owner. |
| `src/core/glm_mtp.cu` | Keep `draft_limit` in the definition and use the renamed sampler namespace, matching the header and preserving request-level limits. |
| `src/core/remote_experts.cpp` (6) | Keep the DLL client include and the HIP open/reserve/upload/compute/cleanup paths. Place upstream's independent process-link branches after them. Native asynchronous/EXL3 dispatch still refuses the DLL, and upstream's warm-up task stops before cleanup. A HIP call never uses a CUDA device pointer. |
| `src/ds4/ds4_main.cpp` (2) | Keep the local braced restore branch and cache-source accounting, add upstream's `!r.cold` condition so explicit cold requests cannot restore, and keep `maya_ds4_main` with upstream environment aliases. One guarded standalone wrapper remains; the common backend keeps its dispatcher. |
| `src/ds4/ds4_model.cu` (3) | Keep the HIP exclusion from the single-CUDA lane shortcut, use `MAYA_USE_HIP`, and preserve the disabled-HIP guard before upstream's remote-process job dispatch. Keep the local helper toggle under `maya::ds4`. The active W7800 profile retains its own helper path; upstream's mixed-process mode remains available separately. |
| `src/program/generate.cpp` | Keep `maya_glm_main`, use upstream environment aliases, and retain the one guarded standalone wrapper. The unified executable has one top-level main. |
| `tests/glm_layer_graph_test.cu` | Keep the stronger local six-capture/no-invalidation assertion for the deterministic synthetic trace; upstream's weaker general check is not duplicated. Not executed. |
| `tests/glm_pack_graph_test.cpp` (2) | Keep the optional expert-profile argument and environment aliases; rename includes/model namespace to `maya`. The fixture can still freeze the production expert placement. Not executed. |
| `tools/test_maya_hip.py` (2) | Keep upstream's explicit Linux platform/MAYA_SH isolation; retain the local OS-specific first-library-directory assertion and upstream's updated GPU label. Not executed. |

The namespace migration also applies to local helper implementations, clients, model additions and their fixtures.
Legacy environment-variable string aliases remain available; source identifiers and build target references follow
the new upstream names. The HIP helper and unified build scripts now pass `MAYA_*` build options explicitly.

## Automatically merged runtime code

The local artifact `runtime-changed-files.txt` inventories the changed source/header/server paths, including the
namespace moves. In addition to the conflicts above, automatically merged runtime files include `maya.py` outside
its conflict blocks, `serve/server.py`, `serve/gpu_map.py`, the other web modules, `src/core/glm_fast_state.hpp`,
`src/core/glm_prefill.cu`, `src/core/glm_model.cu`, the GLM DSA paths, `src/ds4/ds4_model.hpp`, DS4 store/kernel/CPU
lane files, `src/mm3/mm3_main.cpp`, `src/mm3/mm3_model.cu`, `src/mm3/mm3_model.hpp`, MiniMax DSpark and kernel
files, and shared CUDA/HIP/CPU kernels. Upstream's GLM expert-owner/table correctness changes and Windows
queued-copy submission fix remain in place. A clean automatic merge is not treated as runtime validation.

## Build and verification

- CUDA 13.2 / sm_120: the unified `maya-backend` build completed successfully. The first attempt caught an over-broad namespace replacement in GLM DSA's `mmq_strata` references; these references were restored to upstream, and the completed rebuild succeeded.
- HIP 6.4 / gfx1100: `maya-hhelper` built successfully. Static PE export inspection retains all 31 prior ABI names (8 GLM, 12 DS4 and 11 MiniMax). The installed CUDA-side DLL is byte-identical to the HIP output.
- Static Python parsing covers 140 changed Python files; the Monitor JavaScript passes its syntax check. No modules or test cases were run for these syntax checks.
- All three JSON profiles and both expert profiles match the verified pre-merge ZIP byte for byte. The explicit cold-request guard, single dispatcher/wrapper structure and resolved merge markers were checked in the source.
- The plain whitespace check reports upstream CRLF lines; with CRLF recognized, only the two pre-existing extra EOF lines in upstream's Ling kernels remain. No unrelated upstream formatting changes were made.
- Runtime checks, test executables, benchmarks and model/server starts are explicitly deferred until the user gives the go-ahead. Successful builds and unchanged ABI names do not establish runtime correctness or unchanged speed.

Build logs, the source-change inventory, export lists and verification metadata are retained in the local merge-results folder beside the ZIP. The commit message is in English; the merge is local and has not been pushed.
