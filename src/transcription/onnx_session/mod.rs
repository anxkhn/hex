//! ONNX Runtime transcription session supporting Qualcomm QNN (Hexagon NPU),
//! Microsoft DirectML (Adreno DX12 GPU), and CPU fallback.

pub(crate) mod parakeet;
pub(crate) mod runtime;

use std::path::Path;

use color_eyre::eyre::Result;

use crate::app_settings::TranscriptionDevice;
use crate::transcription::SpeechBackend;
use crate::transcription::onnx_session::parakeet::ParakeetOnnxModel;
use crate::transcription::transcript::Transcript;

/// Loaded ONNX speech recognition session.
pub(crate) struct OnnxSession {
    model_dir: std::path::PathBuf,
    model: ParakeetOnnxModel,
}

impl OnnxSession {
    /// Loads an ONNX Parakeet TDT model directory using the requested device
    /// preference (`Auto` -> QNN -> DirectML -> CPU; `Npu` -> QNN -> CPU;
    /// `Gpu` -> DirectML -> CPU; `Cpu` -> CPU).
    pub(crate) fn load(model_dir: &Path, preference: TranscriptionDevice) -> Result<Self> {
        let cache_dir = crate::app_paths::models_dir()
            .ok()
            .map(|dir| dir.join("qnn-cache"));
        let model = ParakeetOnnxModel::load(model_dir, preference, cache_dir.as_deref())?;
        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            model,
        })
    }

    pub(crate) fn run_with_cpu_fallback<R>(
        &mut self,
        mut f: impl FnMut(&mut Self) -> Result<R>,
    ) -> Result<R> {
        let res = f(self);
        match (self.is_accelerated(), res) {
            (_, Ok(val)) => Ok(val),
            (true, Err(error)) => {
                tracing::warn!(
                    error = format!("{error:#}"),
                    "ONNX accelerated run failed; falling back to CPU"
                );
                *self = Self::load(&self.model_dir, TranscriptionDevice::Cpu)?;
                f(self)
            }
            (false, Err(error)) => Err(error),
        }
    }

    pub(crate) fn transcribe(&mut self, samples: &[f32]) -> Result<String> {
        Ok(self.model.transcribe(samples)?.text)
    }

    pub(crate) fn transcribe_timed(&mut self, samples: &[f32]) -> Result<Transcript> {
        self.model.transcribe(samples)
    }

    pub(crate) fn backend(&self) -> SpeechBackend {
        self.model.active_ep().speech_backend()
    }

    pub(crate) fn device_label(&self) -> &str {
        self.model.active_ep().device_label()
    }

    pub(crate) fn is_accelerated(&self) -> bool {
        self.model.active_ep().is_accelerated()
    }
}

pub(crate) fn onnx_device_lines() -> Vec<String> {
    runtime::onnx_device_lines()
}

pub(crate) fn is_qnn_precompiling() -> bool {
    runtime::is_qnn_precompiling()
}

/// Keeps a 1.2 GB QNN HTP context warm for at least 30 min on high-RAM
/// machines (`>= 24 GB` total, `>= 6 GB` available) to avoid ~2.5 s reloads.
pub(crate) fn qnn_idle_unload_floor(
    backend: Option<&SpeechBackend>,
    configured: std::time::Duration,
) -> std::time::Duration {
    if backend.is_some_and(|b| b.kind == "qnn") {
        let (total_mb, avail_mb) = runtime::system_ram_mb();
        if total_mb >= 24_576 && avail_mb >= 6_144 {
            return configured.max(std::time::Duration::from_secs(30 * 60));
        }
    }
    configured
}
