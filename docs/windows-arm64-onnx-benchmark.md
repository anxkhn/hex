# Windows ARM64 (Snapdragon X) ONNX QNN + DirectML benchmark and settings guide

This document records the end-to-end hardware benchmarks, hardware utilization measurements, code signing verification, and settings/routing recommendations for Hex on Windows ARM64 (Qualcomm Snapdragon X Elite).

## Test environment and build

- **Device:** Surface Laptop 7, Snapdragon X Elite X1E80100 (12-core Oryon CPU @ 3.40 GHz), Qualcomm Adreno X1-85 GPU (`LUID 0x0001189E`), Qualcomm Hexagon NPU (`ACPI\QCOM0D0A`, `LUID 0x00013046`), 64 GB RAM.
- **Target:** `aarch64-pc-windows-msvc` release (`hex.exe`).
- **ONNX Runtime:** Official Microsoft ARM64 NuGet packages (`1.24.2`) installed into separate `%LOCALAPPDATA%\hex\runtime\ort-qnn\` (`QnnHtp.dll`) and `ort-dml\` directories, initialized with `with_telemetry(false)`.
- **Models tested:**
  - **Upstream baseline:** `parakeet_unified_en` (`parakeet-unified-en-0.6b-Q8_0.gguf`, `transcribe-cpp` CPU).
  - **Optimized ONNX:** `parakeet_v2_onnx` (`nemo128.onnx`, `vocab.txt`, `decoder_joint-model.int8.onnx`, `encoder-model.int8.onnx` for CPU, and FP32 `encoder-model.onnx` + `encoder-model.onnx.data` for QNN HTP FP16 and DirectML GPU).

## Key optimizations verified on hardware

1. **Encoder precision split (`resolve_for` in `src/transcription/onnx_session/parakeet.rs`):** Dynamic INT8 (`DynamicQuantizeLinear`, `MatMulInteger`, `ConvInteger`) is unsupported on QNN HTP and causes severe CPU/GPU ping-pong on DirectML (~3,600 ms on 11 s audio). Selecting FP32 `encoder-model.onnx` on NPU/GPU/Auto and `encoder-model.int8.onnx` on CPU enabled QNN HTP FP16 partitioning and cut DirectML 11 s inference from ~3,600 ms down to ~1,633 ms.
2. **Symbolic dimension overrides:** Overriding both NeMo export conventions (`batch_size`, `time`, `audio_signal_dynamic_axes_1`, `audio_signal_dynamic_axes_2`, `length_dynamic_axes_1`) gives QNN HTP a fully static `[1, 128, 1501]` 15-second graph.
3. **QNN context binary cache (`ep.context_embed_mode = "0"` in `src/transcription/onnx_session/runtime.rs`):** Writing directly to `<stem>-<hash>.qnn_ctx.onnx` with external `.qnn_ctx_qnn.bin` (1.21 GB) fixes warm cache loading (`GetFileSizeIfValid` error with embed mode 1 / rename). First-run compile takes ~282 s once; every warm load reuses the cached HTP context binary in ~2.45 s.
4. **Truthful EP verification:** `qnn_context_has_ep_nodes()` verifies that QNN actually emitted an `EPContext` subgraph rather than silently falling back to CPU.

## Cold vs. warm startup and model load

| Backend | Cold first-run load | Warm load (resident model avoids this per clip) | Notes |
|---|---:|---:|---|
| GGUF CPU (Upstream) | ~310 ms (+ ~400 ms prewarm) | ~310 ms (+ ~400 ms prewarm) | Smallest cold start, slowest inference |
| ONNX CPU (INT8) | ~2,140 ms | ~2,140 ms | Loads `encoder-model.int8.onnx` |
| DirectML GPU (FP32) | ~3,130 ms | ~3,130 ms | DX12 shader compilation on load |
| QNN NPU (HTP FP16) | ~282,478 ms (one-time) | **~2,460 ms** | Reuses cached 1.21 GB `.qnn_ctx_qnn.bin` |

## End-to-end 4-way benchmark (7 clips, 4 voices, 1.52 s to 132 s)

All 28 runs returned exit code 0 and accurate, matching transcripts. Pure inference time (`InferMs`) excludes model load and GGUF prewarm. Hardware utilization was sampled continuously during each run using Windows performance counters (`\Processor(_Total)\% Processor Time` and `\GPU Engine(*)\Utilization Percentage` separated by Adapter LUID: `0x0001189E` for Adreno X1-85 GPU and `0x00013046` for Hexagon NPU).

### Pure inference latency and real-time speed

| Audio clip | GGUF CPU (Upstream) | ONNX CPU (INT8) | DirectML GPU (FP32) | QNN NPU (HTP FP16) | NPU vs. Upstream GGUF | NPU vs. ONNX CPU |
|---|---:|---:|---:|---:|---:|---:|
| **1.52 s** (Voice A: `term-aiden-1.wav`) | 958 ms (1.6x) | 556 ms (2.7x) | 1,700 ms (0.9x) | **473 ms (3.2x)** | 2.0x faster | 1.18x faster |
| **2.24 s** (Voice B: `term-astra-3.wav`) | 1,344 ms (1.7x) | **541 ms (4.1x)** | 1,436 ms (1.6x) | 867 ms (2.6x) | 1.6x faster | 0.62x (CPU wins) |
| **2.96 s** (Voice C: `distractor-14.wav`) | 1,081 ms (2.7x) | **529 ms (5.6x)** | 1,769 ms (1.7x) | 768 ms (3.9x) | 1.4x faster | 0.69x (CPU wins) |
| **11.0 s** (Voice D: `speed-test.wav`) | 1,696 ms (6.5x) | 886 ms (12.4x) | 1,633 ms (6.7x) | **839 ms (13.1x)** | 2.0x faster | 1.06x faster |
| **33.0 s** (Large) | 4,430 ms (7.4x) | 1,918 ms (17.2x) | 3,621 ms (9.1x) | **1,210 ms (27.3x)** | 3.7x faster | 1.59x faster |
| **66.0 s** (XL) | 7,153 ms (9.2x) | 3,467 ms (19.0x) | 5,283 ms (12.5x) | **1,613 ms (40.9x)** | 4.4x faster | 2.15x faster |
| **132 s** (XXL, 2m 12s) | 13,054 ms (10.1x) | 6,204 ms (21.3x) | 8,834 ms (14.9x) | **2,437 ms (54.2x)** | **5.4x faster** | **2.55x faster** |

### Hardware utilization (CPU / Adreno GPU / Hexagon NPU %)

| Audio clip | Backend | Load (ms) | Infer (ms) | CPU Peak (Avg) | Adreno GPU Peak (Avg) | Hexagon NPU Peak (Avg) |
|---|---|---:|---:|---:|---:|---:|
| 1.52 s (Voice A) | GGUF CPU (Upstream) | 336 | 958 | 53.3% (40.1%) | 4.5% (4.5%) | 0.0% (0.0%) |
| 1.52 s (Voice A) | ONNX CPU (INT8) | 2,309 | 556 | 36.8% (26.6%) | 4.6% (4.5%) | 0.0% (0.0%) |
| 1.52 s (Voice A) | DirectML GPU (FP32) | 3,122 | 1,700 | 31.9% (26.5%) | 38.2% (14.9%) | 0.0% (0.0%) |
| 1.52 s (Voice A) | QNN NPU (HTP FP16) | 2,637 | 473 | 25.0% (20.6%) | 4.7% (4.5%) | 15.8% (5.3%) |
| 11.0 s (Voice D) | GGUF CPU (Upstream) | 305 | 1,696 | 60.5% (50.1%) | 4.5% (4.4%) | 0.0% (0.0%) |
| 11.0 s (Voice D) | ONNX CPU (INT8) | 2,081 | 886 | 39.8% (30.8%) | 4.7% (4.5%) | 0.0% (0.0%) |
| 11.0 s (Voice D) | DirectML GPU (FP32) | 3,112 | 1,633 | 38.3% (28.4%) | 39.7% (15.1%) | 0.0% (0.0%) |
| 11.0 s (Voice D) | QNN NPU (HTP FP16) | 2,482 | 839 | 28.5% (21.1%) | 5.1% (4.6%) | 16.0% (5.3%) |
| 66.0 s (XL) | GGUF CPU (Upstream) | 318 | 7,153 | 66.9% (59.3%) | 4.5% (4.3%) | 0.0% (0.0%) |
| 66.0 s (XL) | ONNX CPU (INT8) | 2,112 | 3,467 | 43.4% (32.2%) | 4.7% (4.4%) | 0.0% (0.0%) |
| 66.0 s (XL) | DirectML GPU (FP32) | 3,191 | 5,283 | 34.7% (25.4%) | 46.4% (22.5%) | 0.0% (0.0%) |
| 66.0 s (XL) | QNN NPU (HTP FP16) | 2,407 | 1,613 | 32.9% (20.8%) | 4.4% (4.3%) | 34.3% (12.5%) |
| **132 s (XXL)** | **GGUF CPU (Upstream)** | 320 | 13,054 | **67.6% (60.2%)** | 4.8% (4.4%) | 0.0% (0.0%) |
| **132 s (XXL)** | **ONNX CPU (INT8)** | 2,144 | 6,204 | **40.7% (33.8%)** | 4.8% (4.5%) | 0.0% (0.0%) |
| **132 s (XXL)** | **DirectML GPU (FP32)** | 3,105 | 8,834 | **26.9% (19.0%)** | **77.1% (33.9%)** | 0.0% (0.0%) |
| **132 s (XXL)** | **QNN NPU (HTP FP16)** | 2,464 | **2,437** | **28.7% (18.8%)** | 4.6% (4.4%) | **45.2% (15.3%)** |

Key hardware observations:
- **Upstream GGUF CPU** saturates the Oryon CPU at 60-68% for 13 seconds on a 2-minute clip.
- **DirectML GPU** genuinely drives the Adreno X1-85 GPU up to **77.1%**, cutting CPU average to 19%, but still runs slower than ONNX CPU INT8 on every clip length because Adreno FP32 throughput + DX12 dispatch overhead loses to 12-core Oryon INT8 SIMD.
- **QNN Hexagon NPU** drives the Hexagon HTP up to **45.2%** while keeping CPU average at **18.8%** and GPU idle (~4.6% desktop baseline), finishing 132 seconds of speech in **2.44 seconds (54.2x real-time)**.

## Settings audit: what to keep, drop, and add

### Relevant existing settings
- `transcription_device` (`src/app_settings.rs`, exposed as `Speech engine` in `src/rune_ui/general.rs`): currently offers `Auto`, `NPU`, `GPU`, `CPU`.
- Model selection (`parakeet_v2_onnx`, `parakeet_v3_onnx`, `parakeet_unified_en`).
- `unload_idle_minutes`: controls when the resident transcription engine unloads.

### Options to drop or hide on Windows ARM64 (Snapdragon X)
1. **Hide `GPU` (DirectML) from the default Snapdragon X picker:** On Snapdragon X, DirectML GPU is slower than ONNX CPU INT8 on every clip length (1.5 s to 132 s), slower than QNN NPU by up to 3.6x, has the longest load time (~3.1 s), and pulls up to 77% GPU while competing with desktop/video workloads. Keep DirectML available for x64 discrete GPUs (NVIDIA/AMD/Intel) or an explicit CLI/env override, and keep the Snapdragon X UI picker clean: **`Auto` (Recommended), `NPU`, `CPU`**.
2. **Do not expose encoder precision (`FP32` vs `INT8`) or QNN context cache toggles in Settings:** Dynamic INT8 fails on QNN HTP and regresses DirectML by >2x. Automatic precision selection per EP (`resolve_for`) should stay internal.
3. **Do not ship dual ORT runtimes (`ort-dml` + `ort-qnn`) in the Snapdragon X installer:** Shipping only `ort-qnn` covers both QNN Hexagon NPU and ONNX CPU INT8, saving disk space and avoiding DLL switching.
4. **Do not default Snapdragon X users to GGUF CPU when ONNX is available:** Even ONNX CPU INT8 is 1.9x to 2.5x faster than GGUF CPU at half the CPU load.

## Final architecture: One Active Encoder

After comparing all strategies against idle, duration, and 5-scenario pressure benchmarks, the implementation uses a single **One Active Encoder** design:

1. **When verified QNN HTP (15 s static window) is ready (`>= 16 GB` total RAM, `>= 6 GB` available RAM):** Route **100% of clips** to the single QNN HTP FP16 encoder. Dropping the secondary CPU INT8 encoder, 8 s / 4 s duration thresholds, 5 s QNN bucket, and CPU-pressure probes saves ~650 MB RAM, avoids a ~2 s lazy load, and keeps 33 s clips at 1.04-1.71 s under every pressure scenario.
2. **When QNN is compiling, unavailable, failed, or on `< 16 GB` / CPU-only devices (or `*.int8.onnx`-only installs):** Route **100% of clips** to the single ONNX CPU INT8 encoder with `(cores - 1).clamp(1, 8)` intra threads and `inter_threads = 1`.
3. **Non-blocking background QNN pre-compilation (`Auto` mode):** Serves immediately on ONNX CPU INT8 (**2,787 ms** wall time vs. **282,478 ms** blocking compile), compiles asynchronously on AC power (deferred while on battery), writes a `.ok` marker after `EPContext` verification, includes `QnnHtp.dll` size in the cache hash, self-heals by invalidating + rebuilding failed caches, and drops the temporary CPU encoder immediately upon hot promotion.
4. **High-RAM QNN idle floor (`src/transcription/engine.rs`):** Enforces a 30-minute floor when Labs idle-unload is enabled only on high-RAM machines (`>= 24 GB` total RAM and `>= 6 GB` available RAM), so 8-16 GB laptops free memory promptly.
5. **Windows `aarch64` DirectML skip in `Auto`:** `Auto` routes `Qnn -> Cpu` on Windows ARM64 (keeping DirectML for x64 discrete GPUs and explicit `Gpu` selection).

### Pure `ParakeetOnnxModel::transcribe()` re-benchmark (excluding process teardown)

Instrumenting `elapsed_ms` directly inside `ParakeetOnnxModel::transcribe()` separates true model inference from CLI/local-API teardown (~450-600 ms):

| Audio clip | Hybrid `Auto` (AC, 8 s) | Route (AC) | Hybrid `Auto` (Battery, 4 s) | Route (Battery) | Upstream GGUF CPU |
|---|---:|---|---:|---|---:|
| **1.52 s** (Small) | **124 ms** (12.3x) | `cpu-int8` | **124 ms** (12.3x) | `cpu-int8` | 996 ms (1.5x) |
| **2.96 s** (Short) | **181 ms** (16.4x) | `cpu-int8` | **187 ms** (15.8x) | `cpu-int8` | 967 ms (3.1x) |
| **5.50 s** (Mid) | 291 ms (18.9x) | `cpu-int8` | **151 ms** (36.4x) | `qnn-npu-15s` | 1,327 ms (4.1x) |
| **11.0 s** (Med) | **156 ms** (70.5x) | `qnn-npu-15s` | **162 ms** (67.9x) | `qnn-npu-15s` | 2,116 ms (5.2x) |
| **66.0 s** (XL, 3 VAD chunks) | **838 ms** (78.8x) | `qnn-npu-15s` | **838 ms** (78.8x) | `qnn-npu-15s` | 7,331 ms (9.0x) |
| **132 s** (XXL, 5 VAD chunks) | **1,858 ms** (71.0x) | `qnn-npu-15s` | **1,858 ms** (71.0x) | `qnn-npu-15s` | 12,686 ms (10.4x) |

Note on the measured crossover: once process teardown is removed, QNN HTP runs a 5.50 s clip in **151 ms** vs. **291 ms** on ONNX CPU INT8, showing the empirical crossover is around ~3 s on Snapdragon X Elite.

### Non-blocking uncached `Auto` verification
- With `.qnn_ctx.onnx.ok` absent and `transcription_device = "auto"`, `hex transcribe --model parakeet_v2_onnx term-aiden-1.wav` completed in **2,787 ms** total wall time (vs. **282,478 ms** cold QNN compile), logged `qnn_precompiling=true` + `ep="cpu"`, and returned `"Aiden is working on the installer."`.

## Artificial system pressure benchmark (33 s speech clip)

All 21 runs across 5 system pressure scenarios exited 0 (`ok=True`):

| Pressure scenario (33 s clip) | Upstream GGUF CPU | ONNX CPU (INT8, 8t) | DirectML GPU (FP32) | QNN NPU (HTP FP16) |
|---|---:|---:|---:|---:|
| **1. Idle** | 4,490 ms | 2,015 ms | 3,681 ms | **~1,172 ms** (warm) |
| **2. CPU Stress** (10 busy workers) | 138,866 ms (2m 19s) | **8,880 ms** (15.6x vs GGUF) | 252,579 ms (4m 13s) | **1,172 ms** (118x vs GGUF, 7.6x vs ONNX CPU) |
| **3. RAM Stress** (12 GB pinned + 2 GB avail) | 310,317 ms (5m 10s) | **3,520 ms** (88x vs GGUF) | 190,605 ms (3m 11s) | **1,036 ms** (299x vs GGUF, 3.4x vs ONNX CPU) |
| **4. GPU Stress** (concurrent DirectML loop) | 314,444 ms (5m 14s) | **2,673 ms** (117x vs GGUF) | 207,790 ms (3m 28s) | **1,705 ms** (184x vs GGUF, 1.6x vs ONNX CPU) |
| **5. NPU Stress** (concurrent QNN loop) | 289,345 ms (4m 49s) | **3,411 ms** (85x vs GGUF) | 187,071 ms (3m 07s) | **1,308 ms** (221x vs GGUF, 2.6x vs ONNX CPU) |
| **3b. RAM Gate** (`Hybrid Auto`, 1.52 s clip) | - | - | - | **203 ms** (`ramGate=True`, skipped 650 MB CPU encoder) |

## Cross-ARM64 and resource-footprint improvements (RAM / ROM / CPU / GPU / NPU)

- **ROM / disk (~650 MB default):** Users do **not** need the 2.4 GB FP32 `encoder-model.onnx`. The ~650 MB `parakeet-tdt-0.6b-v2-int8` folder (`encoder-model.int8.onnx`) is smaller than upstream GGUF (731 MB) and runs 2.2x faster idle and 15.6x-117x faster under system pressure on all ARM64 and x64 CPUs. `ParakeetOnnxModel::load()` detects `*.int8.onnx` and routes straight to ONNX CPU INT8 without attempting QNN compilation.
- **CPU-only devices (no GPU, no NPU):** `will_try_accelerator` resolves directly to `encoder-model.int8.onnx` even in `Auto` mode; `optimal_cpu_intra_threads()` configures `(cores - 1).clamp(1, 8)` + `inter_threads = 1` across 1-core to 64-core ARM64/x64 devices so real-time audio capture and UI stay responsive.
- **RAM protection:** `system_ram_mb()` (`GlobalMemoryStatusEx` on Windows, `/proc/meminfo` on Linux) skips loading the secondary ~650 MB CPU encoder alongside QNN on 8-16 GB devices or when `< 4 GB` RAM is free, and disables the 30-minute QNN idle floor under low RAM.
- **GPU protection:** On Windows `aarch64`, `Auto` routes `Qnn -> Cpu` (skipping slow integrated Adreno/VM DirectML while preserving DirectML for x64 discrete GPUs and explicit `Gpu` selection).
- **CPU-pressure protection:** `cpu_under_pressure()` (non-blocking Win32 `GetSystemTimes`) keeps even short clips on the Hexagon NPU whenever system CPU load is `>= 70%`.
