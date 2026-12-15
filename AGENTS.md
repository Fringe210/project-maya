# Project Maya — local notes (this PC)

## Settings to keep

- Engine: DeepSeek-V4.1-Flash-1017 **Maya-S**, native pack in
  `E:\Maya-data\models\DeepSeek-V4.1-Flash-1017-GGUF\Maya-S\maya-ds4`.
- `E:\project-maya\maya-ds4.json` (ignored by git) must contain:
  - `--dspark on`
  - `--mmap-experts off`
- On this PC (128 GB RAM, Windows) `--mmap-experts auto` keeps the CPU lane's experts in the files: decode ~13.9 tok/s.
  With `off` they are copied into RAM (~92.2 GB, 8383/9393 experts) and decode rises to ~33.7 tok/s.
- Do not drop `--mmap-experts off` during update/setup. `maya.py` (`keep_args`) preserves it, but check it is
  still there after every setup.
  - `"MAYA_DS4_LATE_MB": "1024"` in `env` (since 2026-12-15). `vram-late.txt` and `lane-times.txt` are keyed by
    the engine's compile date and time, so a freshly built `maya-backend.exe` finds no late-VRAM figure: the RTX was
    left with 557 MiB free and the first request failed with "the prompt path's room on CUDA0: out of memory".
    With the setting the load log shows `CUDA0 keeps 1024 MiB free beside the 600 MiB reserve` and ~1589 MiB free.
- Configuration backup: `E:\Maya-data\maya-ds4-config.backup.json` (older: helper at 32 GB, no
  `MAYA_DS4_LATE_MB`). The configuration before the HIP ring: `E:\Maya-data\maya-ds4-config.pre-ring-2026-12-15.json`.
  If a setup rewrites `maya-ds4.json`, restore from here (or add `--mmap-experts off` back into `args` and
  `MAYA_DS4_LATE_MB` back into `env`).
- Build: `cmd /c build-maya.bat` (CUDA 13.2, arch 120, local `third_party/llama.cpp`).
  `build/MAYA-BUILD.json` can be stale: `maya.py` refreshes it at startup.
  The HIP helper DLL (`build/maya-hhelper.dll`, `DS4_HIP_HELPER_DLL`) is built in `build-hip` with ROCm 6.4
  (`tools/hip/build_ds4_helper_windows.bat`, or `cmake --build build-hip --target maya-hhelper` after vcvars64 with
  ROCm's `bin` on `PATH`). Engine and DLL must both have the ring exports for the ring mode.
- HIP ring mode (commit `3d5a6256`): the W7800 helper gets a window's layers queued ahead and waits for the requests
  on the GPU; the service thread yields instead of 1 ms naps. The load log must show `HIP helper: ring mode` and
  `helper check passed`. Switches for A/B tests: `MAYA_DS4_HIP_RING=0`, `MAYA_DS4_SERVICE_YIELD=0`.
  Results and scripts: `bench/results/ds4-ring-2026-12-15/CONFRONTO.md`.
  Binaries before the ring: `build/maya-backend-v1216-pre-ring.exe`, `build/maya-hhelper-v1216-pre-ring.dll`.
- Last verified: v1.2.16 + HIP ring (`3d5a6256`), 2026-12-15. On the 9 November fixture's code answers 87.1-87.5
  tok/s (69.4 for the same build without ring and yield); in production, warm, 96.2 tok/s with ~1 ms a token of
  helper wait; 8230 CPU-lane experts (90.5 GB) copied into RAM.
- Disk E: was down to 3.3 GB free on 2026-12-15: under 8 GB the server keeps conversations in RAM only.

## Branch merges and conflicts

1. Read each conflict block **in full**, without truncated previews, plus 15 lines of context before and after in
   the already merged file. If a preview we generated is cut short, print it again in full: do not conclude on
   something we have not read entirely.
2. Resolve **statement by statement**, not block by block. An empty side of ours does not mean "take theirs": a
   block with N lines added on one side can hold independent statements, and the merge also keeps ours that sit
   right after it.
3. For every statement kept, say what it does at runtime (effect, order, output emitted, who consumes it) and
   check it is not duplicated in the merged file: `printf`/`READY`, protocol messages, initialisations, repeated
   side effects.
   Real case (`src/ds4/ds4_main.cpp`, the v1.1.50 merge): in block 742-749 keep only `INFO logit_bias=1` and the
   `--parallel` branch, while the `READY` pair stays in the following position our code already uses; taking both
   sides emits `READY` twice, the first time before the cache is initialised.
4. "Cleanly auto-merged" does not mean verified. List the files merged automatically that touch executed code
   (`maya.py`, `serve/server.py`, the kernels in `src/core/*`, `src/ds4/*`, `src/mm3/*`) and, for those, compile
   and run the tests that exercise them. When a check is not possible, say so instead of assuming it passed.
5. In the final report, for every conflict: which side was kept for each statement, why, and the runtime effect
   expected.
