# Upstream v1.2.31 integration

Integration done on 2026-12-19 from fork revision `8560b13b` (v1.2.19 + the HIP ring); upstream tag v1.2.31
resolves to `3c63a56cafd8337439cfb52b659a878f877fd1b1`. This merge includes releases v1.2.20 through v1.2.31
(344 commits): DeepSeek-V4.1-Flash-1214 Maya-S and Maya-M, Mistral 5 Nano (`maya-nemochonk`), FITQ for DeepSeek,
the Monitor's unified-memory labels and the other fixes listed in `CHANGELOG.md`.

Before the merge: branch `backup/pre-1231-20261219` (= `8560b13b`) and the uncommitted GLM work in seven files saved
as `E:\Maya-data\glm-local-changes-2026-12-19.patch` (also in `stash@{0}` for `CMakeLists.txt`). That work is not part
of the merge commit and stays uncommitted in the working tree, unchanged.

## Preserved local behaviour

- The unified `build/maya-backend.exe` (DeepSeek, GLM, MiniMax) and its exception in `refresh_engine`.
- The W7800 HIP helper: helper selection when only the HIP DLL is present, the ring mode and its shutdown order,
  the IQ-only build of the DLL (`MAYA_DS4_IQ_ONLY` guards on `graphs::Dyn`).
- The Monitor's all-VRAM ("fullGpu") card and the `hip:N` cards in the GPU map.
- The local profiles (`maya-ds4.json` and the others) are untouched by the merge.

## Conflict decisions and effects

Each conflict block was read in full with its surrounding code and resolved statement by statement.

| File / block | Kept | Runtime effect |
| --- | --- | --- |
| `src/ds4/ds4_model.cu` includes | Both: ours `ds4_helper_client.hpp`, upstream's `ds4_adapt.hpp` | The HIP DLL client and upstream's adaptive drafting helpers both compile in. |
| `src/ds4/ds4_model.cu` helper selection | Ours `helper_id >= 0 \|\| hip_helper`, then upstream's new `file_experts` RAM clamp | The W7800 is still selected when it is the only helper. Upstream's clamp counts only CPU-lane experts: `helper_owned` already excludes `hip_slot` experts. With `--mmap-experts off` (this PC) the clamp does not run. |
| `src/ds4/ds4_model.cu` `helper_close` | Ours: the HIP branch (DLL reset, ring pointers cleared, early return); then upstream's per-device `hp_by_dev` report loop | Same shutdown order as before for the HIP helper; upstream's CUDA-helper report now covers each device. |
| `src/ds4/ds4_gguf.cu` `win_experts` | Upstream's split into `win_experts` (with `skip_combine`) and `win_experts_combine`; our `MAYA_DS4_IQ_ONLY` guard on both functions' `graphs::Dyn` | The HIP DLL (IQ-only build) still compiles. Our DLL calls `win_experts(a, s)` with the default `skip_combine = false`, so it runs the same combine kernel with the same arguments as before. |
| `maya.py` `refresh_engine` | Ours: no early return for `maya-backend`; upstream's `maya-nemochonk` target and executable in the list | A start still refreshes the unified backend when the source changed; Mistral 5 Nano's engine is refreshed the same way. |
| `serve/telemetry.py` GPU map entry | All four keys: ours `backend`, `device`; upstream's `integrated`, `vram_dedicated` | `serve/gpu_map.py` (auto-merged) reads all four: the W7800 keeps its `hip:N` card, APUs get their memory labels. |
| `serve/web/monitor.js` experts card (3 blocks) | Ours: `fullGpu` (title, "AMD VRAM", no tip, all-VRAM note); upstream's labels from the memory topology and its unified-memory note | On this PC (two discrete cards) the topology is "discrete": the card reads as before; APUs get upstream's labels. |
| `serve/web/monitor.js` hardware card | Upstream's VRAM line (with the unified-memory note); ours "hottest of N reporting cards" | The temperature line counts only cards that report one (the W7800 may not). |
| `README.md` (2) | Upstream's eight-model line plus our unified-backend sentence; upstream's licence line for Qwen4 and Mistral 5 Nano plus our whole unified-backend section | Documentation only. |
| `CHANGELOG.md` | The fork's Unreleased section, then every upstream release note; one new integration entry | Documentation only. |

Auto-merged files changed on both sides that run code: `CMakeLists.txt`, `serve/gpu_map.py`, `serve/server.py`,
`src/ds4/ds4_main.cpp`, `src/ds4/ds4_model.hpp`, `tools/ds4/pack.py` (and their tests). `ds4_main.cpp` still prints
one `READY` pair (after the cache initialisation); upstream's changes there are the `--repeatable` last window and
the `ram_kind` STAT field.

## Verification

Builds (CUDA 13.2, sm_120; ROCm 6.4 for the DLL): `maya-backend`, `maya-nemochonk` (in `build-fix` and in `build/`
through `maya.py`'s own `compile_engine`, so the stamp names both) and `maya-hhelper.dll` in `build-hip`, which still
exports every `ds4h_ring_*` entry point.

Python tests: `serve.test_telemetry` 45 OK, `tools.test_maya_hip` 88 OK, `tools.test_setup_nemochonk` 26 OK.
`serve.test_dashboard` 65 of 68 and `serve.test_server` 189 of 190: the four failures fail the same way on the
pre-merge tree (`backup/pre-1231-20261219`). Three are the Italian Windows locale (the page formats `2,0 GB/s` and
`10.240` where the tests expect `2.0` and `10,240`); `WebUiOff.test_off_serves_only_the_api` reads a 401 body that the
server sends with a chunked header.

DeepSeek-V4.1-Flash-1214 Maya-S, the production profile (`maya-ds4.json`: 524288 context, DSpark on, mmap-experts off,
the W7800 ring), the 9-request fixture of 9 November, ABBA order. Only the engine and the DLL change between runs.
Results in `bench/results/merge-v1.2.31-2026-12-19/`.

| Run | Decode (code answers) | Tokens a round | Verify a round | Whole round | Prefill 16K | Return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pre-1231` (v1.2.19 + ring) | 96.90 t/s | 2.84 | 22.04 ms | 29.3 ms | 1074 t/s | 0.255 s |
| `v1231-b` | 93.14 t/s | 2.70 | 20.32 ms | 29.0 ms | 1067 t/s | 0.178 s |
| `v1231-c` | 98.69 t/s | 2.86 | 21.39 ms | 29.0 ms | 1040 t/s | 0.181 s |
| `pre-1231-b` | 107.32 t/s | 3.16 | 22.48 ms | 29.5 ms | 1036 t/s | 0.191 s |

The engine's work a round is the same or slightly lower after the merge (verify -6%, the whole round -1%). The decode
figure follows the tokens accepted a round, which depend on the sampled text: the same pre-merge binaries gave 2.84
and 3.16 (96.9 and 107.3 t/s). Every run: ring mode, helper check passed, ~1.3-1.6 ms of helper wait a token, no
fallback, the three document codes recovered, 16323 tokens reused on the return.

The first merged run (`v1231`) stopped at load: `HIP upload: helper: uploaded expert byte mismatch` (layer 9, expert
7). The upload path (file read, pinned stage, copy, read-back compare) is unchanged by the merge, and the next run
uploaded the same selection (`8bdd9b8f5c483b84`) and passed. With a SHA-256 of a correct 44 GB file computed wrong
once the same day under full load, this points at a transient memory or transfer error on this PC, not at the code.
