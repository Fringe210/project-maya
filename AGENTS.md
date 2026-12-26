# Project Maya — local notes (this PC)

## Settings to keep

- Engine: DeepSeek-V4.1-Flash-1214 **Maya-S** (since 2026-12-17; the 1017 pack is no longer on disk), native pack in
  `E:\Maya-data\models\DeepSeek-V4.1-Flash-1214-GGUF\Maya-S\maya-ds4`, 524288 context, slots in
  `E:\project-maya\data\ds4-slots-1214`.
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
- Last verified: v1.2.42 merge (`5ba93efa`) + HIP ring, 2026-12-26, on DeepSeek-V4.1-Flash-1214 Maya-S (production
  profile, the 9 November fixture, ABBA against v1.2.31): 101.5 and 105.2 tok/s on the code answers against 98.5 and
  102.5 before, the 16K document prefill 1268 against 956 tok/s (+33%), whole round 28.0 against 29.0 ms at the same
  tokens a round (2.87-2.92); 1687 MiB free on the RTX after load. `docs/MERGE-V1.2.42.md`,
  `bench/results/merge-v1.2.42-2026-12-26/`. `maya-backend` defines `MAYA_DS4_HAS_SM120A` itself (CMakeLists): keep it
  when upstream changes how `maya-ds4` gets it. Binaries before v1.2.42: `build/maya-backend-v1231-pre-1242.exe`,
  `build/maya-hhelper-v1231-pre-1242.dll`, `build/maya-nemochonk-v1231-pre-1242.exe`,
  `build/MAYA-BUILD-v1231-pre-1242.json`; branch `backup/pre-1242-20261226`; the GLM work before it in
  `E:\Maya-data\glm-local-changes-2026-12-26.patch`.
- Before: v1.2.31 merge + HIP ring, 2026-12-19, on DeepSeek-V4.1-Flash-1214 Maya-S (production profile, the
  9 November fixture, ABBA against v1.2.19 + ring): 93.1 and 98.7 tok/s on the code answers against 96.9 and 107.3
  before; the engine's work a verify round is the same or slightly lower (whole round 29.0 against 29.3-29.5 ms), the
  decode figure follows the tokens accepted a round (2.70-3.16, sampled text). 4384 experts (40 GB) on the W7800,
  6373 CPU-lane experts (58.1 GB) copied into RAM, ~1.3-1.6 ms a token of helper wait.
  `docs/MERGE-V1.2.31.md`, `bench/results/merge-v1.2.31-2026-12-19/`.
  Binaries before v1.2.31: `build/maya-backend-v1219-pre-1231.exe`, `build/maya-hhelper-v1219-pre-1231.dll`,
  `build/MAYA-BUILD-v1219-pre-1231.json`; branch `backup/pre-1231-20261219`.
- Earlier: v1.2.16 + HIP ring (`3d5a6256`), 2026-12-15, on the 1017 Maya-S: 87.1-87.5 tok/s on the fixture (69.4
  without ring and yield), 96.2 warm in production.
- Disk E: was down to 3.3 GB free on 2026-12-15 (33 GB on 2026-12-19): under 8 GB the server keeps conversations in
  RAM only.
- On 2026-12-19 two transient data errors under full load: a SHA-256 of a correct 44 GB file computed wrong once, and
  once `HIP upload: helper: uploaded expert byte mismatch` at load (the next start passed, same experts). If loads
  fail that way again, test the RAM before suspecting the code.
- Python's `requests` (huggingface_hub, `hf download`) fails the TLS check on this PC (`CERTIFICATE_VERIFY_FAILED`);
  `curl` works. maya.py's own setup downloads worked on 2026-12-19.

## Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) Maya-L

- Files in `F:\model\NemoChonk-Nano-95B-A7B-Preview` (`Maya-L\` two shards, `vision\` mmproj, tokenizer in
  `maya-nemochonk\tokenizer`), refusal direction in `F:\model\refusal-directions`. F: is a USB SSD (Crucial X6): the
  model needs it plugged in. SHA-256 checked against `tools/nemochonk/download.json` (v1.2.31 pins).
- Config `maya-nemochonk-maya-l.json` (git-ignored), written by
  `maya.py --setup --model nemochonk-maya-l --models-dir F:\model --context 1048576 --gpus 0 --no-start --yes`:
  RTX PRO 6000 only (the W7800 is not used by this engine), the trained 1048576 context, KV auto (7.03 GiB: K/V
  in q8 above 512K, indexer keys f16), MTP drafting auto, vision on demand, ablation loaded but off.
- Start: `AVVIA-MISTRAL-NANO.bat` (local, untracked: refuses to start while `maya-backend.exe` runs, since both use
  the RTX and port 8080) or `run-maya-nemochonk-maya-l.bat` (the setup's). `START-MAYA.bat`'s menu lists only
  DeepSeek, GLM and MiniMax.
- Verified 2026-12-19: whole model on the RTX (40 layers, 52.7 GiB + MTP), first load 233 s from F:, 33 s warm;
  at 1M context 71.0 of 102.6 GB VRAM in use after load (66.4 at 256K), 31.7 GB free;
  answers at 170-235 tok/s, thinking at 163-180 tok/s, 302 new prompt tokens in 146 ms; MTP drafts 68-77% kept.
  `bench/results/merge-v1.2.31-2026-12-19/CONFRONTO.md`.

- `--parallel N` on this PC (v1.2.42, 2026-12-26, 512K a conversation): the total stays ~160-167 tok/s and is split
  between the conversations - on one GPU `maya-nemochonk` runs them one after another (its batched decode steps,
  `MAYA_NC_BATCH` / `MAYA_NC_STEP_BATCH`, need tensor parallel over 2+ identical GPUs; MTP rounds are per
  conversation). KV `auto` (F16) at 512K is 6.04 GB a slot: 6 slots keep every expert in VRAM, 8 push 2910 experts
  to RAM (-30%). `--kv q8` is 3.21 GB a slot: 8 x 512K fit with ~13 GB free. The production profile is unchanged
  (1M, one slot). `bench/results/mistral-parallel-2026-12-26/RISULTATI.md`.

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
