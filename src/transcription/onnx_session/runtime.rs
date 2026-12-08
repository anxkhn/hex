//! Dynamic ONNX Runtime initialization and execution provider selection for
//! Qualcomm QNN (Hexagon NPU), Microsoft DirectML (Adreno / DX12 GPU), and CPU.
//!
//! Uses `ort`'s `load-dynamic` mode so Hex keeps `+crt-static` on Windows ARM64
//! and loads verified user-local `ort-qnn` / `ort-dml` runtime directories with
//! telemetry disabled.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use color_eyre::eyre::{Result, WrapErr, bail, eyre};
use ort::ep::directml::{DeviceFilter, PerformancePreference};
use ort::ep::qnn::PerformanceMode;
use ort::ep::{self, ExecutionProviderDispatch};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use sha2::{Digest, Sha256};

use crate::app_settings::TranscriptionDevice;
use crate::transcription::SpeechBackend;

/// Resolved execution provider that actually bound to an ONNX session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ActiveEp {
    Qnn,
    DirectMl,
    Cpu,
}

impl ActiveEp {
    pub(crate) fn kind(self) -> &'static str {
        match self {
            Self::Qnn => "qnn",
            Self::DirectMl => "directml",
            Self::Cpu => "cpu",
        }
    }

    pub(crate) fn device_label(self) -> &'static str {
        match self {
            Self::Qnn => "Qualcomm Hexagon NPU (QNN HTP)",
            Self::DirectMl => "DirectML GPU (DX12)",
            Self::Cpu => "ONNX Runtime CPU",
        }
    }

    pub(crate) fn speech_backend(self) -> SpeechBackend {
        SpeechBackend {
            kind: self.kind().to_owned(),
            device: self.device_label().to_owned(),
            crash_fallback: false,
        }
    }

    pub(crate) fn is_accelerated(self) -> bool {
        matches!(self, Self::Qnn | Self::DirectMl)
    }
}

/// Runtime paths discovered when initializing ONNX Runtime.
#[derive(Clone, Debug)]
pub(crate) struct OrtRuntimeInfo {
    pub(crate) qnn_backend_path: Option<PathBuf>,
    pub(crate) directml_available: bool,
}

static ORT_INIT: OnceLock<OrtRuntimeInfo> = OnceLock::new();
static ORT_INIT_LOCK: Mutex<()> = Mutex::new(());
static QNN_PRECOMPILING: AtomicBool = AtomicBool::new(false);
static QNN_PRECOMPILE_LOCK: Mutex<()> = Mutex::new(());

/// Marker file written only after a QNN context binary finishes compiling and
/// passes `EPContext` verification, preventing half-written caches from being
/// treated as ready across reloads or process exits.
fn qnn_cache_ok_marker(ctx_path: &Path) -> PathBuf {
    let mut name = ctx_path.as_os_str().to_os_string();
    name.push(".ok");
    PathBuf::from(name)
}

/// True while a background QNN HTP context binary compilation is running.
pub(crate) fn is_qnn_precompiling() -> bool {
    QNN_PRECOMPILING.load(Ordering::Relaxed)
}

/// Returns true if a verified QNN HTP context cache exists for `(model_path, static_dims)`.
pub(crate) fn qnn_context_is_cached(
    cache_dir: &Path,
    model_path: &Path,
    static_dims: &[(&str, i64)],
) -> bool {
    let ctx_path = qnn_context_cache_path(cache_dir, model_path, static_dims);
    ctx_path.is_file() && qnn_cache_ok_marker(&ctx_path).is_file()
}

/// Loads an already-verified cached QNN HTP context binary without ever
/// triggering a synchronous recompile.
pub(crate) fn load_cached_qnn_session(
    cache_dir: &Path,
    model_path: &Path,
    static_dims: &[(&str, i64)],
) -> Result<Session> {
    let info = ensure_ort_initialized(TranscriptionDevice::Npu)?;
    let ctx_path = qnn_context_cache_path(cache_dir, model_path, static_dims);
    if !ctx_path.is_file() || !qnn_cache_ok_marker(&ctx_path).is_file() {
        bail!(
            "verified QNN context cache not ready at {}",
            ctx_path.display()
        );
    }
    let session = commit_qnn_session(&ctx_path, info, None, &[])?;
    tracing::info!(
        cache = %ctx_path.display(),
        "reused cached QNN context binary"
    );
    Ok(session)
}

/// Returns true when the QNN HTP runtime library is available for `preference`.
pub(crate) fn qnn_available(preference: TranscriptionDevice) -> bool {
    ensure_ort_initialized(preference)
        .map(|info| info.qnn_backend_path.is_some())
        .unwrap_or(false)
}

/// Returns true when a DirectML-capable ONNX Runtime directory is available.
pub(crate) fn directml_available(preference: TranscriptionDevice) -> bool {
    ensure_ort_initialized(preference)
        .map(|info| info.directml_available)
        .unwrap_or(false)
}

/// Compiles a QNN HTP context binary asynchronously so the first dictation can
/// run immediately on ONNX CPU INT8 without blocking for ~4-5 min.
pub(crate) fn start_qnn_precompile_background(
    model_path: PathBuf,
    cache_dir: PathBuf,
    static_dims: Vec<(String, i64)>,
) -> bool {
    if QNN_PRECOMPILING.swap(true, Ordering::AcqRel) {
        return false;
    }
    struct ResetPrecompileOnDrop;
    impl Drop for ResetPrecompileOnDrop {
        fn drop(&mut self) {
            QNN_PRECOMPILING.store(false, Ordering::Release);
        }
    }
    let spawned = std::thread::Builder::new()
        .name("hex-qnn-precompile".to_owned())
        .spawn(move || {
            let _reset = ResetPrecompileOnDrop;
            let _guard = QNN_PRECOMPILE_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let Ok(info) = ensure_ort_initialized(TranscriptionDevice::Npu) else {
                tracing::warn!("background QNN pre-compilation skipped: ORT init failed");
                return;
            };
            let dims_ref: Vec<(&str, i64)> =
                static_dims.iter().map(|(k, v)| (k.as_str(), *v)).collect();
            let ctx_path = qnn_context_cache_path(&cache_dir, &model_path, &dims_ref);
            let marker = qnn_cache_ok_marker(&ctx_path);
            if ctx_path.is_file() && marker.is_file() {
                return;
            }
            let _ = std::fs::create_dir_all(&cache_dir);
            let _ = std::fs::remove_file(&marker);
            let _ = std::fs::remove_file(&ctx_path);
            match commit_qnn_session(&model_path, info, Some(&ctx_path), &dims_ref) {
                Ok(_session) if qnn_context_has_ep_nodes(&ctx_path) => {
                    let _ = std::fs::write(&marker, b"ok");
                    tracing::info!(
                        cache = %ctx_path.display(),
                        "finished background QNN HTP context pre-compilation"
                    );
                }
                Ok(_) => {
                    let _ = std::fs::remove_file(&ctx_path);
                    tracing::warn!(
                        model = %model_path.display(),
                        "background QNN pre-compile produced no EPContext nodes"
                    );
                }
                Err(error) => {
                    let _ = std::fs::remove_file(&ctx_path);
                    tracing::warn!(
                        model = %model_path.display(),
                        error = %format!("{error:#}"),
                        "background QNN HTP context pre-compilation failed"
                    );
                }
            }
        });
    if spawned.is_err() {
        QNN_PRECOMPILING.store(false, Ordering::Release);
        return false;
    }
    true
}

/// Removes a broken QNN context cache and its `.ok` marker so background
/// pre-compilation can cleanly rebuild it.
pub(crate) fn invalidate_qnn_context_cache(
    cache_dir: &Path,
    model_path: &Path,
    static_dims: &[(&str, i64)],
) {
    let ctx_path = qnn_context_cache_path(cache_dir, model_path, static_dims);
    let _ = std::fs::remove_file(qnn_cache_ok_marker(&ctx_path));
    let _ = std::fs::remove_file(&ctx_path);
}

/// Returns `(total_physical_mb, available_physical_mb)` for RAM-aware routing
/// across 8 GB / 16 GB / 64 GB ARM64 machines. Supports `HEX_AVAIL_RAM_MB` for testing.
pub(crate) fn system_ram_mb() -> (u64, u64) {
    let mut total_mb = 0_u64;
    let mut avail_mb = 0_u64;
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut mem = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        // SAFETY: `mem` is a valid repr(C) Win32 MEMORYSTATUSEX with `length` initialized.
        if unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 {
            total_mb = mem.total_phys / (1024 * 1024);
            avail_mb = mem.avail_phys / (1024 * 1024);
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        total_mb = kb / 1024;
                    }
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        avail_mb = kb / 1024;
                    }
                }
            }
        }
    }
    if let Ok(override_val) = std::env::var("HEX_AVAIL_RAM_MB")
        && let Ok(mb) = override_val.parse::<u64>()
    {
        avail_mb = mb;
    }
    (total_mb, avail_mb)
}

/// Returns true when the machine is running on battery power (used to avoid
/// starting a ~4.5 min background QNN compile while unplugged).
pub(crate) fn on_battery_power() -> bool {
    if let Ok(override_val) = std::env::var("HEX_POWER_SOURCE") {
        if override_val.eq_ignore_ascii_case("battery") {
            return true;
        }
        if override_val.eq_ignore_ascii_case("ac") {
            return false;
        }
    }
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct SystemPowerStatus {
            ac_line_status: u8,
            battery_flag: u8,
            battery_life_percent: u8,
            system_status_flag: u8,
            battery_life_time: u32,
            battery_full_life_time: u32,
        }
        unsafe extern "system" {
            fn GetSystemPowerStatus(lp_system_power_status: *mut SystemPowerStatus) -> i32;
        }
        let mut status = SystemPowerStatus {
            ac_line_status: 255,
            battery_flag: 0,
            battery_life_percent: 255,
            system_status_flag: 0,
            battery_life_time: 0,
            battery_full_life_time: 0,
        };
        // SAFETY: `status` is a valid mutable pointer to a repr(C) Win32 SYSTEM_POWER_STATUS.
        if unsafe { GetSystemPowerStatus(&mut status) } != 0 {
            return status.ac_line_status == 0;
        }
    }
    false
}

/// Optimal intra-op CPU thread count for ONNX Runtime across all ARM64 devices
/// (4-core Pi 5, 8-core 8cx/X Plus, 12-core X Elite, 16+ core Apple/Ampere VMs):
/// leaves 1 core free for real-time audio capture & UI and caps at 8 to avoid
/// thread-pool contention.
pub(crate) fn optimal_cpu_intra_threads() -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    cores.saturating_sub(1).clamp(1, 8)
}

#[cfg(target_os = "windows")]
const ORT_DYLIB_NAME: &str = "onnxruntime.dll";
#[cfg(not(target_os = "windows"))]
const ORT_DYLIB_NAME: &str = "libonnxruntime.so";

#[cfg(target_os = "windows")]
const QNN_HTP_LIB_NAME: &str = "QnnHtp.dll";
#[cfg(not(target_os = "windows"))]
const QNN_HTP_LIB_NAME: &str = "libQnnHtp.so";

/// Candidate search directories for ONNX Runtime and QNN/DirectML DLLs,
/// ordered according to `preference` so `ort-qnn` and `ort-dml` stay separate.
pub(crate) fn runtime_search_dirs(preference: TranscriptionDevice) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(explicit) = std::env::var("ORT_DYLIB_PATH") {
        let path = PathBuf::from(explicit);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            dirs.push(parent.to_path_buf());
        }
    }
    let subdirs: &[&str] = match preference {
        TranscriptionDevice::Gpu => &["ort-dml", "ort", "ort-qnn"],
        TranscriptionDevice::Npu => &["ort-qnn", "ort", "ort-dml"],
        TranscriptionDevice::Auto | TranscriptionDevice::Cpu => &["ort-qnn", "ort-dml", "ort"],
    };
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        for sub in subdirs {
            dirs.push(exe_dir.join("runtime").join(sub));
            dirs.push(exe_dir.join(sub));
        }
        dirs.push(exe_dir.to_path_buf());
    }
    if let Ok(models) = crate::app_paths::models_dir()
        && let Some(local) = models.parent()
    {
        for sub in subdirs {
            dirs.push(local.join("runtime").join(sub));
        }
    }
    dirs
}

/// Locates an existing `onnxruntime.dll` / `libonnxruntime.so`. Never falls
/// back to a bare filename so Windows cannot load a planted or System32 DLL.
pub(crate) fn locate_ort_dylib(preference: TranscriptionDevice) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("ORT_DYLIB_PATH") {
        let path = PathBuf::from(explicit);
        if path.is_file() {
            return Some(path);
        }
    }
    for dir in runtime_search_dirs(preference) {
        let candidate = dir.join(ORT_DYLIB_NAME);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Locates an existing `QnnHtp.dll` / `libQnnHtp.so` for Qualcomm Hexagon HTP.
pub(crate) fn locate_qnn_htp_library(search_dirs: &[PathBuf]) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("HEX_QNN_BACKEND_PATH") {
        let path = PathBuf::from(explicit);
        if path.is_file() {
            return Some(path);
        }
    }
    for dir in search_dirs {
        let candidate = dir.join(QNN_HTP_LIB_NAME);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Checks whether a DirectML-capable ORT directory is present on Windows.
fn detect_directml(dylib_dir: Option<&Path>, search_dirs: &[PathBuf]) -> bool {
    if !cfg!(target_os = "windows") {
        return false;
    }
    if let Some(dir) = dylib_dir
        && (dir.join("DirectML.dll").is_file()
            || dir
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains("dml")))
    {
        return true;
    }
    search_dirs
        .iter()
        .any(|dir| dir.join("DirectML.dll").is_file())
}

/// Initializes ONNX Runtime once with telemetry disabled. Failed attempts are
/// not cached so installing the runtime while Hex is open works without restart.
pub(crate) fn ensure_ort_initialized(
    preference: TranscriptionDevice,
) -> Result<&'static OrtRuntimeInfo> {
    if let Some(info) = ORT_INIT.get() {
        return Ok(info);
    }
    let _guard = ORT_INIT_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(info) = ORT_INIT.get() {
        return Ok(info);
    }
    let info = init_ort_once(preference)?;
    let _ = ORT_INIT.set(info);
    ORT_INIT
        .get()
        .ok_or_else(|| eyre!("ONNX Runtime initialization state missing"))
}

fn init_ort_once(preference: TranscriptionDevice) -> Result<OrtRuntimeInfo> {
    let search_dirs = runtime_search_dirs(preference);
    let Some(dylib_path) = locate_ort_dylib(preference) else {
        bail!(
            "ONNX Runtime library ({ORT_DYLIB_NAME}) not found; run scripts/setup-windows-arm64-ort.ps1 or set ORT_DYLIB_PATH"
        );
    };
    let dylib_dir = dylib_path.parent();
    let qnn_backend_path = locate_qnn_htp_library(&search_dirs);
    let directml_available = detect_directml(dylib_dir, &search_dirs);

    let builder = ort::init_from(&dylib_path).map_err(|error| {
        eyre!(
            "failed to load ONNX Runtime from {} ({error}); run scripts/setup-windows-arm64-ort.ps1 or set ORT_DYLIB_PATH",
            dylib_path.display()
        )
    })?;
    let committed = builder.with_name("hex-onnx").with_telemetry(false).commit();

    if !committed {
        tracing::debug!("ONNX Runtime environment was already initialized");
    }

    tracing::info!(
        dylib = %dylib_path.display(),
        qnn_backend = ?qnn_backend_path,
        directml_available,
        "initialized ONNX Runtime (telemetry disabled)"
    );

    Ok(OrtRuntimeInfo {
        qnn_backend_path,
        directml_available,
    })
}

/// Ordered candidate execution providers for a user's `TranscriptionDevice` choice.
pub(crate) fn candidate_eps(
    preference: TranscriptionDevice,
    qnn_available: bool,
    directml_available: bool,
) -> Vec<ActiveEp> {
    match preference {
        TranscriptionDevice::Cpu => vec![ActiveEp::Cpu],
        TranscriptionDevice::Npu => {
            let mut eps = Vec::with_capacity(2);
            if qnn_available {
                eps.push(ActiveEp::Qnn);
            }
            eps.push(ActiveEp::Cpu);
            eps
        }
        TranscriptionDevice::Gpu => {
            let mut eps = Vec::with_capacity(2);
            if directml_available {
                eps.push(ActiveEp::DirectMl);
            }
            eps.push(ActiveEp::Cpu);
            eps
        }
        TranscriptionDevice::Auto => {
            let mut eps = Vec::with_capacity(3);
            if qnn_available {
                eps.push(ActiveEp::Qnn);
            }
            // On Windows ARM64, integrated GPUs (Adreno/VM) lose to ONNX CPU INT8
            // on every clip length while pulling up to 77% GPU; keep DirectML in
            // Auto for x64 discrete GPUs and explicit `Gpu` selection only.
            if directml_available && !cfg!(all(target_os = "windows", target_arch = "aarch64")) {
                eps.push(ActiveEp::DirectMl);
            }
            eps.push(ActiveEp::Cpu);
            eps
        }
    }
}

/// Builds a collision-free QNN context cache path keyed by model path, file
/// size, and static dimension overrides so v2 and v3 models never collide.
pub(crate) fn qnn_context_cache_path(
    cache_dir: &Path,
    model_path: &Path,
    static_dims: &[(&str, i64)],
) -> PathBuf {
    let mut hasher = Sha256::new();
    hasher.update(b"hex-qnn-ctx-v1\0");
    let canonical = std::fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    hasher.update(canonical.to_string_lossy().as_bytes());
    if let Ok(meta) = std::fs::metadata(model_path) {
        hasher.update(meta.len().to_le_bytes());
    }
    if let Some(info) = ORT_INIT.get()
        && let Some(qnn_path) = info.qnn_backend_path.as_ref()
        && let Ok(meta) = std::fs::metadata(qnn_path)
    {
        hasher.update(meta.len().to_le_bytes());
    }
    for &(name, value) in static_dims {
        hasher.update(name.as_bytes());
        hasher.update(b"=");
        hasher.update(value.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    cache_dir.join(format!("{stem}-{hex}.qnn_ctx.onnx"))
}

/// Builds an ONNX session for `model_path`, trying each candidate EP in order
/// with strict error checking so the returned `ActiveEp` truthfully reflects
/// the hardware that bound.
pub(crate) fn build_session(
    model_path: &Path,
    preference: TranscriptionDevice,
    qnn_cache_dir: Option<&Path>,
    static_dims: &[(&str, i64)],
) -> Result<(Session, ActiveEp)> {
    let info = ensure_ort_initialized(preference)?;
    let candidates = candidate_eps(
        preference,
        info.qnn_backend_path.is_some(),
        info.directml_available,
    );
    let mut last_error = None;

    for ep in candidates {
        match build_session_for_ep(model_path, ep, info, qnn_cache_dir, static_dims) {
            Ok(session) => return Ok((session, ep)),
            Err(error) => {
                tracing::warn!(
                    ep = ep.kind(),
                    model = %model_path.display(),
                    error = %format!("{error:#}"),
                    "ONNX execution provider failed; falling back to next candidate"
                );
                last_error = Some(error);
            }
        }
    }

    Err(last_error.unwrap_or_else(|| {
        eyre!(
            "no ONNX execution provider could load {}",
            model_path.display()
        )
    }))
}

fn build_session_for_ep(
    model_path: &Path,
    ep: ActiveEp,
    info: &OrtRuntimeInfo,
    qnn_cache_dir: Option<&Path>,
    static_dims: &[(&str, i64)],
) -> Result<Session> {
    if ep == ActiveEp::Qnn
        && let Some(cache_dir) = qnn_cache_dir
    {
        let _guard = QNN_PRECOMPILE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let ctx_path = qnn_context_cache_path(cache_dir, model_path, static_dims);
        let marker = qnn_cache_ok_marker(&ctx_path);
        if ctx_path.is_file() && (marker.is_file() || qnn_context_has_ep_nodes(&ctx_path)) {
            match commit_qnn_session(&ctx_path, info, None, &[]) {
                Ok(session) => {
                    if !marker.is_file() {
                        let _ = std::fs::write(&marker, b"ok");
                    }
                    tracing::info!(
                        cache = %ctx_path.display(),
                        "reused cached QNN context binary"
                    );
                    return Ok(session);
                }
                Err(error) => {
                    tracing::warn!(
                        cache = %ctx_path.display(),
                        error = %format!("{error:#}"),
                        "cached QNN context failed to load; regenerating"
                    );
                    let _ = std::fs::remove_file(&marker);
                    let _ = std::fs::remove_file(&ctx_path);
                }
            }
        }
        let _ = std::fs::create_dir_all(cache_dir);
        let _ = std::fs::remove_file(&marker);
        let _ = std::fs::remove_file(&ctx_path);
        // Write directly to ctx_path because ep.context_embed_mode="0" records a
        // relative path to its companion .bin file based on the output filename.
        let session = commit_qnn_session(model_path, info, Some(&ctx_path), static_dims)?;
        if !qnn_context_has_ep_nodes(&ctx_path) {
            let _ = std::fs::remove_file(&ctx_path);
            bail!(
                "QNN HTP did not partition any subgraphs for {}",
                model_path.display()
            );
        }
        let _ = std::fs::write(&marker, b"ok");
        return Ok(session);
    }

    if ep == ActiveEp::Qnn {
        return commit_qnn_session(model_path, info, None, static_dims);
    }

    let mut builder = Session::builder()
        .map_err(|error| eyre!("failed to create ORT session builder: {error}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|error| eyre!("failed to set ORT optimization level: {error}"))?;

    let dispatch: ExecutionProviderDispatch = match ep {
        ActiveEp::Qnn => unreachable!("handled above"),
        ActiveEp::DirectMl => {
            // DirectML mandates sequential execution and disabled memory pattern.
            builder = builder
                .with_parallel_execution(false)
                .map_err(|error| eyre!("failed to set sequential execution for DirectML: {error}"))?
                .with_memory_pattern(false)
                .map_err(|error| eyre!("failed to disable memory pattern for DirectML: {error}"))?;
            ep::DirectML::default()
                .with_performance_preference(PerformancePreference::HighPerformance)
                .with_device_filter(DeviceFilter::Gpu)
                .build()
                .error_on_failure()
        }
        ActiveEp::Cpu => {
            builder = builder
                .with_intra_threads(optimal_cpu_intra_threads())
                .map_err(|error| eyre!("failed to set CPU intra threads: {error}"))?
                .with_inter_threads(1)
                .map_err(|error| eyre!("failed to set CPU inter threads: {error}"))?;
            ep::CPU::default().build().error_on_failure()
        }
    };

    builder = builder
        .with_execution_providers([dispatch])
        .map_err(|error| eyre!("failed to register {} EP: {error}", ep.kind()))?;

    builder
        .commit_from_file(model_path)
        .map_err(|error| {
            eyre!(
                "failed to commit ONNX model {} on {}: {error}",
                model_path.display(),
                ep.kind()
            )
        })
        .wrap_err_with(|| format!("ONNX {} session initialization failed", ep.kind()))
}

fn qnn_context_has_ep_nodes(ctx_path: &Path) -> bool {
    let Ok(bytes) = std::fs::read(ctx_path) else {
        return false;
    };
    bytes.windows(b"EPContext".len()).any(|w| w == b"EPContext")
}

fn commit_qnn_session(
    model_path: &Path,
    info: &OrtRuntimeInfo,
    write_context_to: Option<&Path>,
    static_dims: &[(&str, i64)],
) -> Result<Session> {
    let qnn_path = info
        .qnn_backend_path
        .as_ref()
        .ok_or_else(|| eyre!("QnnHtp backend library was not found"))?;
    // Level1 runs constant folding (folding Shape/ConstantOfShape with overridden
    // static dims) while keeping the graph compatible with EPContext caching.
    let opt_level = if write_context_to.is_some() {
        GraphOptimizationLevel::Level1
    } else {
        GraphOptimizationLevel::Level3
    };
    let mut builder = Session::builder()
        .map_err(|error| eyre!("failed to create ORT session builder: {error}"))?
        .with_optimization_level(opt_level)
        .map_err(|error| eyre!("failed to set ORT optimization level: {error}"))?;

    if let Some(ctx_path) = write_context_to {
        builder = builder
            .with_config_entry("ep.context_enable", "1")
            .map_err(|error| eyre!("failed to enable QNN context cache: {error}"))?
            .with_config_entry("ep.context_embed_mode", "0")
            .map_err(|error| eyre!("failed to set QNN context embed mode: {error}"))?
            .with_config_entry("ep.context_file_path", ctx_path.to_string_lossy().as_ref())
            .map_err(|error| eyre!("failed to set QNN context file path: {error}"))?;
    }
    for &(name, value) in static_dims {
        builder = builder
            .with_dimension_override(name, value)
            .map_err(|error| eyre!("failed to override dimension {name}={value}: {error}"))?;
    }
    let dispatch = ep::QNN::default()
        .with_backend_path(qnn_path.to_string_lossy())
        .with_performance_mode(PerformanceMode::HighPerformance)
        .with_htp_fp16_precision(true)
        .with_htp_graph_finalization_optimization_mode(2)
        .build()
        .error_on_failure();

    builder = builder
        .with_execution_providers([dispatch])
        .map_err(|error| eyre!("failed to register qnn EP: {error}"))?;

    builder
        .commit_from_file(model_path)
        .map_err(|error| {
            eyre!(
                "failed to commit ONNX model {} on qnn: {error}",
                model_path.display()
            )
        })
        .wrap_err("ONNX qnn session initialization failed")
}

/// Human-readable ONNX / QNN / DirectML device status lines for `hex model devices`.
pub(crate) fn onnx_device_lines() -> Vec<String> {
    let dirs = runtime_search_dirs(TranscriptionDevice::Auto);
    let dylib = locate_ort_dylib(TranscriptionDevice::Auto);
    let qnn = locate_qnn_htp_library(&dirs);
    let dml_dylib = locate_ort_dylib(TranscriptionDevice::Gpu);
    let dml = detect_directml(dml_dylib.as_deref().and_then(Path::parent), &dirs);

    let mut lines = Vec::new();
    lines.push(match dylib {
        Some(path) => format!("ONNX Runtime: {} (found)", path.display()),
        None => format!("ONNX Runtime: {ORT_DYLIB_NAME} (not installed locally)"),
    });
    lines.push(format!(
        "  QNN (Hexagon NPU): {}",
        match qnn {
            Some(path) => format!("ready ({})", path.display()),
            None => "unavailable (QnnHtp.dll not found)".to_owned(),
        }
    ));
    lines.push(format!(
        "  DirectML (DX12 GPU): {}",
        if dml { "ready" } else { "unavailable" }
    ));
    lines.push("  CPU: ready (ONNX Runtime CPU fallback)".to_owned());
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_prefers_qnn_then_directml_then_cpu() {
        let expected_both = if cfg!(all(target_os = "windows", target_arch = "aarch64")) {
            vec![ActiveEp::Qnn, ActiveEp::Cpu]
        } else {
            vec![ActiveEp::Qnn, ActiveEp::DirectMl, ActiveEp::Cpu]
        };
        let expected_dml_only = if cfg!(all(target_os = "windows", target_arch = "aarch64")) {
            vec![ActiveEp::Cpu]
        } else {
            vec![ActiveEp::DirectMl, ActiveEp::Cpu]
        };
        assert_eq!(
            candidate_eps(TranscriptionDevice::Auto, true, true),
            expected_both
        );
        assert_eq!(
            candidate_eps(TranscriptionDevice::Auto, false, true),
            expected_dml_only
        );
        assert_eq!(
            candidate_eps(TranscriptionDevice::Auto, false, false),
            vec![ActiveEp::Cpu]
        );
    }

    #[test]
    fn explicit_device_preferences_honor_selection_with_cpu_fallback() {
        assert_eq!(
            candidate_eps(TranscriptionDevice::Npu, true, true),
            vec![ActiveEp::Qnn, ActiveEp::Cpu]
        );
        assert_eq!(
            candidate_eps(TranscriptionDevice::Gpu, true, true),
            vec![ActiveEp::DirectMl, ActiveEp::Cpu]
        );
        assert_eq!(
            candidate_eps(TranscriptionDevice::Cpu, true, true),
            vec![ActiveEp::Cpu]
        );
    }

    #[test]
    fn qnn_cache_keys_distinguish_different_model_directories() {
        let cache = Path::new("/tmp/qnn-cache");
        let v2 = Path::new("/models/parakeet-v2/encoder-model.int8.onnx");
        let v3 = Path::new("/models/parakeet-v3/encoder-model.int8.onnx");
        let p2 = qnn_context_cache_path(cache, v2, &[("batch_size", 1)]);
        let p3 = qnn_context_cache_path(cache, v3, &[("batch_size", 1)]);
        assert_ne!(p2, p3);
    }

    #[test]
    fn speech_backend_reports_truthful_kind_and_label() {
        let qnn = ActiveEp::Qnn.speech_backend();
        assert_eq!(qnn.kind, "qnn");
        assert!(qnn.device.contains("Hexagon"));
        assert!(!qnn.crash_fallback);

        let dml = ActiveEp::DirectMl.speech_backend();
        assert_eq!(dml.kind, "directml");
        assert!(dml.device.contains("DirectML"));
    }
}
