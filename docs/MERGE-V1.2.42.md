# Upstream v1.2.42 integration

Integration done on 2026-12-26 from fork revision `d00164ad` (v1.2.31 + the HIP ring + the Mistral 5 Nano 1M notes);
upstream tag v1.2.42 resolves to `88ece2c496c36576945dcedd6d1932503efe0dab`. This merge includes releases v1.2.32
through v1.2.42 (238 commits): Hy4.1-Flash, Mistral 5 Nano's KVarN caches, concurrent drafting and multi-GPU work,
DeepSeek's DSpark sampled drafting and Blackwell `sm_120a` kernels, GLM's TP slice reads and helper fail-closed health,
per-GPU `--reserve-gb`, and the other fixes listed in `CHANGELOG.md`.

Before the merge: branch `backup/pre-1242-20261226` (= `d00164ad`); the uncommitted GLM work in seven files saved as
`E:\Maya-data\glm-local-changes-2026-12-26.patch` and in `stash@{0}`. That work is not part of the merge commit and
goes back into the working tree, uncommitted, after it. Binaries before the merge: `build/maya-backend-v1231-pre-1242.exe`,
`build/maya-hhelper-v1231-pre-1242.dll`, `build/maya-nemochonk-v1231-pre-1242.exe`, `build/MAYA-BUILD-v1231-pre-1242.json`.

## Preserved local behaviour

- The unified `build/maya-backend.exe` (DeepSeek, GLM, MiniMax) and its exception in `refresh_engine`.
- The W7800 HIP helper: the ring mode, the service thread's yield (`MAYA_DS4_SERVICE_YIELD`), the IQ-only DLL build.
- The GLM HIP helper's CPU fallback when a helper call fails (the experts move to the CPU lane, the answer stays whole).
- The Monitor's all-VRAM ("fullGpu") card and the `hip:N` card in the GPU map.
- The local profiles (`maya-ds4.json` and the others) are untouched by the merge.

## Conflict decisions and effects

Each conflict block was read in full with its surrounding code and resolved statement by statement.

| File / block | Kept | Runtime effect |
| --- | --- | --- |
| `src/ds4/ds4_model.cu` helper service thread, idle wait | Upstream's `cpu_relax()` at the top of the wait and its clock read every 256 spins (`idle_spins`); ours: past 2 ms of quiet `std::this_thread::yield()` when `kYield` (`MAYA_DS4_SERVICE_YIELD`, 1 on Windows), else the 20 us sleep. Our second `cpu_relax()` dropped (upstream's at the top already runs every spin) | The ring's service thread still never takes a 1 ms Windows timer tick between windows; it now looks at the clock (and so may yield) once every 256 spins instead of every spin. |
| `src/core/glm_fast_state.hpp` helper members | Both: ours (HIP cache state, `helper_fallback`, source byte counters); upstream's `helper_fault`, `mark_helper_failed()`, `helper_fault_hit()`, `helper_ok()` | Independent members: the HIP cache and upstream's sticky helper-health checks both compile in. |
| `src/core/glm_fast_path.cu` helper `insert` at reserve | Upstream's `mark_helper_failed(err)` on a failed insert; our condition `integrated() \|\| (hip && !hip_vram_only)` for the `kRHelper` RAM state | An insert failure is now logged once (`glm helper link: FAILED: ...`) and sticky; the W7800's RAM-tier backing states are as before. |
| `src/core/glm_fast_path.cu` `fast_helper_adapt` | Upstream's `helper_ok(err)` check first, then our early return for the HIP helper | A failed helper (of either kind) now stops at the boundary with its error; the HIP helper still does no adaptive swaps. |
| `src/core/glm_fast_path.cu` synchronous helper route | Upstream's form (local `h_err`, fault injection, `mark_helper_failed`); ours: for the HIP helper, `hip_disable()`, the route's helper experts moved to the CPU lane (`cpu_blob`), `helper_fallback` counted, the one stderr line | The out-of-process link helper fails closed as upstream intends; the in-process W7800 helper still falls back to the CPU lane and the request completes with whole answers (later routes see `hip_enabled() == false` and route those experts to the CPU lane directly). `ans->part` is zeroed before the call by upstream's code. |
| `serve/telemetry.py` `Telemetry.__init__` signature | Both: ours `helper_amd_index`; upstream's `extra_amd`, `extra_nv` | `serve/server.py` (auto-merged) passes all three. |
| `serve/telemetry.py` card list | Upstream's `sources` list; our `hip:N` helper card (backend `hip`) added as a source of kind `amd`; upstream's `extra_amd` / `extra_nv` numbering through `_next_index()`, which skips the `hip:N` card; `self.idx` without the `hip:N` card; `self.cards` keeps the string index for it | The W7800 keeps its `hip:N` card in the GPU map; a mixed-vendor setup that also names the same AMD card through `extra_amd` gets no duplicate (same PCI address), and no `int("hip:0")` failure. New test: `test_hip_helper_card_beside_mixed_extra_amd`. |
| `serve/telemetry.py` `_gpu_reads` | Upstream's (by `sources`) | Reads the `hip:N` card through its source like any AMD card; NVML cards in one call. |
| `serve/web/monitor.js` experts card title | Ours `fullGpu ? "Experts in GPU memory"`; upstream's `ncGpu` in the "no answer yet" line | Our all-VRAM title; Mistral 5 Nano on GPU shows its expert count before the first answer. |
| `README.md` intro | Upstream's new intro plus our "NVIDIA and AMD together (this fork)" bullet | Documentation only. |
| `README.md` DeepSeek benchmarks | Upstream's table (moved up); our RTX PRO 6000 + W7800 row added to it | Documentation only. |
| `README.md` credits | Upstream's link to `CREDITS.md` and `LICENSES.md`; our whole "One CUDA backend, three model families" section | Documentation only. |
| `CHANGELOG.md` | The fork's Unreleased section with one new integration entry, then every upstream release note | Documentation only. |

## Outside the conflicts

- `CMakeLists.txt`: upstream builds `maya_ds4_sm120a` (native Blackwell kernels) and defines `MAYA_DS4_HAS_SM120A=1` on
  `maya-ds4` only. The unified `maya-backend` takes the engines' sources and link libraries but not their compile
  definitions (copying them would bring `maya-mm3`'s `MAYA_DS4_IQ_ONLY`), so the definition is repeated on
  `maya-backend` when the library exists. Without it the RTX PRO 6000 build would link the library and never call it.

Auto-merged files changed on both sides that run code: `CMakeLists.txt`, `maya.py`, `serve/server.py`,
`serve/telemetry.py`, `serve/web/monitor.js`, `include/maya/core/glm_model.hpp`, `include/maya/hip_compat/cublas_v2.h`,
`src/core/glm_fast_path.cu`, `src/core/glm_fast_state.hpp`, `src/core/glm_prefill.cu`, `src/core/remote_experts.cpp`,
`src/ds4/ds4_gguf.cu`, `src/ds4/ds4_main.cpp`, `src/ds4/ds4_model.cu`, `src/ds4/ds4_model.hpp`, `src/mm3/mm3_main.cpp`,
`src/mm3/mm3_model.cu`, `src/mm3/mm3_model.hpp`. `ds4_main.cpp` still prints one `READY` line (after the cache
initialisation); `ds4_gguf.cu` keeps the `MAYA_DS4_IQ_ONLY` guards; `maya.py` keeps the `maya-backend` target.

## Verification

Builds of the merge commit alone, without the uncommitted GLM work (CUDA 13.2, sm_120 with the `120a-real` Blackwell
library; ROCm 6.4 for the DLL): `maya-backend` and `maya-nemochonk` in `build/` (`build-maya.bat`), `maya-hhelper.dll`
in `build-hip`. `maya-backend`'s `ds4_kernels.cu` compiles with `MAYA_DS4_HAS_SM120A=1` and `MAYA_UNIFIED_BACKEND=1`.
The DLL exports every `ds4h_ring_*` entry point; against the v1.2.31 DLL it lacks only `glmh_prefill`,
`glmh_prefill_q8` and `glmh_prefill_supported`, which come from the uncommitted GLM work (the old DLL was built with
it applied).

Python tests: `serve.test_telemetry` 46 OK (one new), `tools.test_maya_hip` 88 OK, `tools.test_setup_nemochonk` 34 OK.
`serve.test_dashboard` 66 of 71 and `serve.test_server` 202 of 204. The five dashboard failures and
`WebUiOff.test_off_serves_only_the_api` fail the same way on pure upstream v1.2.42 (a worktree of the tag): the
Italian Windows locale (`2,0 GB/s`, `10.240`, `0,5 GB` where the tests expect `2.0`, `10,240`, `0.5`) and the 401 body
sent with a chunked header. `SharedSettings.test_only_strata_s_own_page_may_set_them` reset its connection once
during the full run while two builds loaded the CPU; alone it passes three runs out of three, and pure upstream's full
run had one such reset in another test (`ModelManagement.test_on_unless_the_config_turns_it_off`).

DeepSeek-V4.1-Flash-1214 Maya-S, the production profile (`maya-ds4.json`: 524288 context, DSpark on, mmap-experts off,
the W7800 ring, `MAYA_DS4_LATE_MB=1024`), the 9-request fixture of 9 November, ABBA order. Only the engine and the DLL
change between runs; both sides built with the uncommitted GLM work. Results in
`bench/results/merge-v1.2.42-2026-12-26/`.

| Run | Decode (code answers) | Tokens a round | Verify a round | Whole round | Prefill 16K | Return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre-1242` (v1.2.31) | 98.46 t/s | 2.89 | 21.87 ms | 29.4 ms | 957 t/s | 0.187 s |
| `v1242` | 101.48 t/s | 2.87 | 20.25 ms | 28.3 ms | 1271 t/s | 0.178 s |
| `v1242-b` | 105.17 t/s | 2.92 | 21.43 ms | 27.7 ms | 1265 t/s | 0.177 s |
| `pre-1242-b` (v1.2.31) | 102.52 t/s | 2.92 | 21.76 ms | 28.5 ms | 954 t/s | 0.185 s |

The 16K document prefill is 33% faster (1268 against 956 t/s, both runs of each side). Decode is 103.3 against 100.5
t/s (+2.8%) at the same tokens accepted a round (2.87-2.92): the whole round is 28.0 against 29.0 ms. Free VRAM on the
RTX after load: 1687 MiB against 1585-1589. Every run: ring mode, helper check passed, 4384 experts on the W7800,
~6330 CPU-lane experts (53.8 GB) in RAM, 1.1-1.6 ms of helper wait a token, no fallback, the three document codes
recovered, 16323 tokens reused on the return, no load error.
