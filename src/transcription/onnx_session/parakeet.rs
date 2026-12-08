//! NeMo Parakeet TDT ONNX inference engine (`nemo128.onnx` preprocessor +
//! `encoder-model[.int8].onnx` + `decoder_joint-model[.int8].onnx` + `vocab.txt`).
//!
//! Supports:
//! - **QNN (Hexagon HTP NPU):** fixed-window padded chunks (`QNN_WINDOW_SAMPLES`)
//!   so the encoder receives static input shapes required by QNN HTP.
//! - **DirectML (Adreno DX12 GPU) & CPU:** variable-length clips up to 30 s per
//!   chunk.

use std::fs;
use std::path::{Path, PathBuf};

use color_eyre::eyre::{Result, WrapErr, bail, eyre};
use ndarray::{Array1, Array2, Array3, ArrayD, IxDyn};
use ort::session::Session;
use ort::value::TensorRef;

use crate::app_settings::TranscriptionDevice;
use crate::transcription::onnx_session::runtime::{
    ActiveEp, build_session, directml_available, invalidate_qnn_context_cache, is_qnn_precompiling,
    load_cached_qnn_session, on_battery_power, qnn_available, qnn_context_is_cached,
    start_qnn_precompile_background, system_ram_mb,
};
use crate::transcription::transcript::{Transcript, TranscriptSegment};

const SAMPLE_RATE: usize = 16_000;
/// 15 s fixed window used on QNN HTP so the encoder sees a constant shape (1501 mel frames).
pub(crate) const QNN_WINDOW_SAMPLES: usize = 15 * SAMPLE_RATE;
/// 30 s maximum chunk on DirectML / CPU to bound peak memory and latency.
const MAX_CHUNK_SAMPLES: usize = 30 * SAMPLE_RATE;

const QNN_STATIC_DIMS_15S: [(&str, i64); 5] = [
    ("batch_size", 1),
    ("time", 1501),
    ("audio_signal_dynamic_axes_1", 1),
    ("audio_signal_dynamic_axes_2", 1501),
    ("length_dynamic_axes_1", 1),
];
/// Maximum symbols emitted per encoder frame to guarantee termination.
const MAX_SYMBOLS_PER_STEP: usize = 10;
/// Parakeet TDT LSTM decoder hidden state dimensions: `[2, 1, 640]`.
const DECODER_LAYERS: usize = 2;
const DECODER_HIDDEN: usize = 640;
/// Encoder subsampling frame stride in milliseconds (80 ms per encoder frame).
const ENCODER_FRAME_MS: i64 = 80;

/// Resolved ONNX model directory files for Parakeet TDT.
#[derive(Clone, Debug)]
pub(crate) struct ParakeetOnnxFiles {
    pub(crate) preprocessor: PathBuf,
    pub(crate) encoder: PathBuf,
    pub(crate) decoder_joint: PathBuf,
    pub(crate) vocab: PathBuf,
}

impl ParakeetOnnxFiles {
    pub(crate) fn resolve(dir: &Path) -> Result<Self> {
        Self::resolve_for(dir, TranscriptionDevice::Cpu)
    }

    pub(crate) fn resolve_for(dir: &Path, preference: TranscriptionDevice) -> Result<Self> {
        let preprocessor = dir.join("nemo128.onnx");
        // QNN HTP and DirectML accelerate FP32/FP16 graphs natively whereas dynamic-INT8
        // exports use DynamicQuantizeLinear/MatMulInteger that bounce back to CPU.
        let encoder_order: &[&str] = match preference {
            TranscriptionDevice::Cpu => &["encoder-model.int8.onnx", "encoder-model.onnx"],
            TranscriptionDevice::Npu | TranscriptionDevice::Gpu | TranscriptionDevice::Auto => {
                &["encoder-model.onnx", "encoder-model.int8.onnx"]
            }
        };
        let encoder = pick_existing(dir, encoder_order)
            .ok_or_else(|| eyre!("missing encoder-model[.int8].onnx in {}", dir.display()))?;
        let decoder_joint = pick_existing(
            dir,
            &["decoder_joint-model.int8.onnx", "decoder_joint-model.onnx"],
        )
        .ok_or_else(|| {
            eyre!(
                "missing decoder_joint-model[.int8].onnx in {}",
                dir.display()
            )
        })?;
        let vocab = dir.join("vocab.txt");

        if !preprocessor.is_file() {
            bail!("missing nemo128.onnx in {}", dir.display());
        }
        if !vocab.is_file() {
            bail!("missing vocab.txt in {}", dir.display());
        }
        Ok(Self {
            preprocessor,
            encoder,
            decoder_joint,
            vocab,
        })
    }
}

fn pick_existing(dir: &Path, names: &[&str]) -> Option<PathBuf> {
    names
        .iter()
        .map(|name| dir.join(name))
        .find(|path| path.is_file())
}

/// Loaded Parakeet TDT ONNX sessions and vocabulary.
///
/// Keeps a single active encoder: QNN HTP FP16 (15 s static window) whenever a
/// verified context binary is ready, or ONNX CPU INT8 otherwise.
pub(crate) struct ParakeetOnnxModel {
    preprocessor: Session,
    encoder: Session,
    pending_qnn_reload: Option<(PathBuf, PathBuf)>,
    decoder_joint: Session,
    vocab: Vec<String>,
    blank_id: usize,
    encoder_ep: ActiveEp,
}

impl ParakeetOnnxModel {
    pub(crate) fn load(
        model_dir: &Path,
        preference: TranscriptionDevice,
        qnn_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        // On CPU-only devices (no NPU and no GPU accelerator), pick the INT8
        // encoder directly even in Auto/Npu/Gpu mode so CPU never runs 4x larger FP32.
        let will_try_accelerator = match preference {
            TranscriptionDevice::Cpu => false,
            TranscriptionDevice::Npu => qnn_available(preference),
            TranscriptionDevice::Gpu => directml_available(preference),
            TranscriptionDevice::Auto => {
                qnn_available(preference)
                    || (!cfg!(all(target_os = "windows", target_arch = "aarch64"))
                        && directml_available(preference))
            }
        };
        let resolve_pref = if will_try_accelerator {
            preference
        } else {
            TranscriptionDevice::Cpu
        };
        let files = ParakeetOnnxFiles::resolve_for(model_dir, resolve_pref)?;
        let (vocab, blank_id) = load_vocab(&files.vocab)?;

        // Dynamic-INT8 exports (`*.int8.onnx`) use DynamicQuantizeLinear/MatMulInteger
        // which QNN HTP rejects and DirectML bounces back to CPU. If only the ~650 MB
        // INT8 encoder is present, run directly on ONNX CPU INT8 without attempting QNN.
        let encoder_is_dynamic_int8 = files
            .encoder
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".int8.onnx"));
        // On 8 GB machines or under tight RAM (< 16 GB total or < 6 GB available),
        // keep Auto on the lean ~650 MB ONNX CPU INT8 encoder instead of compiling
        // or loading a 1.21 GB QNN HTP context.
        let (total_mb, avail_mb) = system_ram_mb();
        let qnn_ram_ok = total_mb >= 16_384 && avail_mb >= 6_144;
        let effective_pref = if encoder_is_dynamic_int8
            || (preference == TranscriptionDevice::Auto && !qnn_ram_ok)
        {
            TranscriptionDevice::Cpu
        } else {
            preference
        };

        // Preprocessor (`nemo128.onnx`) is lightweight STFT/mel math with dynamic
        // audio length; run it on CPU so QNN/DirectML focus on the heavy encoder.
        let (preprocessor, _) =
            build_session(&files.preprocessor, TranscriptionDevice::Cpu, None, &[])
                .wrap_err("failed to load Parakeet preprocessor (nemo128.onnx)")?;

        // In Auto mode, never block the user for the ~282 s first-run QNN HTP compile:
        // if QNN is available but uncached, serve immediately on ONNX CPU INT8 and
        // pre-compile the QNN context binary in the background.
        let mut pending_qnn_reload = None;
        let (encoder, encoder_ep) = if effective_pref == TranscriptionDevice::Auto
            && let Some(cache_dir) = qnn_cache_dir
            && qnn_available(effective_pref)
            && !qnn_context_is_cached(cache_dir, &files.encoder, &QNN_STATIC_DIMS_15S)
        {
            let cpu_encoder_path = pick_existing(
                model_dir,
                &["encoder-model.int8.onnx", "encoder-model.onnx"],
            )
            .unwrap_or_else(|| files.encoder.clone());
            let dims = QNN_STATIC_DIMS_15S
                .iter()
                .map(|&(k, v)| (k.to_owned(), v))
                .collect();
            let started = if on_battery_power() {
                tracing::info!(
                    "on battery power; deferring background QNN HTP compile until AC power"
                );
                false
            } else {
                start_qnn_precompile_background(
                    files.encoder.clone(),
                    cache_dir.to_path_buf(),
                    dims,
                )
            };
            tracing::info!(
                started,
                encoder = %files.encoder.display(),
                "QNN context uncached in Auto mode; serving on ONNX CPU INT8 while pre-compiling NPU cache"
            );
            pending_qnn_reload = Some((files.encoder.clone(), cache_dir.to_path_buf()));
            build_session(&cpu_encoder_path, TranscriptionDevice::Cpu, None, &[])
                .wrap_err("failed to load Parakeet CPU fallback encoder during QNN pre-compile")?
        } else if effective_pref == TranscriptionDevice::Auto
            && let Some(cache_dir) = qnn_cache_dir
            && qnn_available(effective_pref)
        {
            // Foreground Auto load is strictly cache-only: if the cached context fails
            // to load, invalidate it, trigger background rebuild, and serve on CPU INT8.
            match load_cached_qnn_session(cache_dir, &files.encoder, &QNN_STATIC_DIMS_15S) {
                Ok(session) => (session, ActiveEp::Qnn),
                Err(error) => {
                    tracing::warn!(
                        error = %format!("{error:#}"),
                        "cached QNN context failed in Auto mode; invalidating cache and rebuilding in background"
                    );
                    invalidate_qnn_context_cache(cache_dir, &files.encoder, &QNN_STATIC_DIMS_15S);
                    let dims = QNN_STATIC_DIMS_15S
                        .iter()
                        .map(|&(k, v)| (k.to_owned(), v))
                        .collect();
                    start_qnn_precompile_background(
                        files.encoder.clone(),
                        cache_dir.to_path_buf(),
                        dims,
                    );
                    pending_qnn_reload = Some((files.encoder.clone(), cache_dir.to_path_buf()));
                    let cpu_encoder_path = pick_existing(
                        model_dir,
                        &["encoder-model.int8.onnx", "encoder-model.onnx"],
                    )
                    .unwrap_or_else(|| files.encoder.clone());
                    build_session(&cpu_encoder_path, TranscriptionDevice::Cpu, None, &[])
                        .wrap_err("failed to load Parakeet CPU fallback encoder")?
                }
            }
        } else {
            build_session(
                &files.encoder,
                effective_pref,
                qnn_cache_dir,
                &QNN_STATIC_DIMS_15S,
            )
            .wrap_err("failed to load Parakeet encoder ONNX session")?
        };

        // Decoder/joint is a small recurrent step loop; CPU avoids per-step GPU/NPU
        // launch overhead on DirectML/QNN while keeping total decode in milliseconds.
        let (decoder_joint, _) =
            build_session(&files.decoder_joint, TranscriptionDevice::Cpu, None, &[])
                .wrap_err("failed to load Parakeet decoder_joint ONNX session")?;

        tracing::info!(
            ep = encoder_ep.kind(),
            qnn_precompiling = pending_qnn_reload.is_some(),
            vocab_size = vocab.len(),
            blank_id,
            dir = %model_dir.display(),
            "loaded Parakeet TDT ONNX model"
        );

        Ok(Self {
            preprocessor,
            encoder,
            pending_qnn_reload,
            decoder_joint,
            vocab,
            blank_id,
            encoder_ep,
        })
    }

    pub(crate) fn active_ep(&self) -> ActiveEp {
        self.encoder_ep
    }

    fn maybe_promote_precompiled_qnn(&mut self) {
        let Some((encoder_path, cache_dir)) = self.pending_qnn_reload.clone() else {
            return;
        };
        if is_qnn_precompiling()
            || !qnn_context_is_cached(&cache_dir, &encoder_path, &QNN_STATIC_DIMS_15S)
        {
            return;
        }
        // Cache-only promotion: drop the temporary CPU encoder immediately to save ~650 MB RAM.
        match load_cached_qnn_session(&cache_dir, &encoder_path, &QNN_STATIC_DIMS_15S) {
            Ok(qnn_session) => {
                self.encoder = qnn_session;
                self.encoder_ep = ActiveEp::Qnn;
                self.pending_qnn_reload = None;
                tracing::info!("promoted Parakeet encoder to cached QNN HTP NPU session");
            }
            Err(error) => {
                tracing::warn!(
                    error = %format!("{error:#}"),
                    "failed to promote pre-compiled QNN context; staying on CPU"
                );
                invalidate_qnn_context_cache(&cache_dir, &encoder_path, &QNN_STATIC_DIMS_15S);
                self.pending_qnn_reload = None;
            }
        }
    }

    /// Transcribes 16 kHz mono PCM samples into a `Transcript` with segment timestamps.
    pub(crate) fn transcribe(&mut self, samples: &[f32]) -> Result<Transcript> {
        if samples.is_empty() {
            return Ok(Transcript::default());
        }

        self.maybe_promote_precompiled_qnn();

        let started = std::time::Instant::now();
        let chunks = partition_chunks(samples, self.encoder_ep == ActiveEp::Qnn);
        let mut all_segments = Vec::new();
        let mut text_parts = Vec::new();

        for chunk in chunks {
            let chunk_start_ms = ((chunk.start_sample as u64) * 1000 / (SAMPLE_RATE as u64)) as i64;
            let (chunk_text, chunk_segments) =
                self.transcribe_chunk(&chunk.samples, chunk.valid_samples, chunk_start_ms)?;
            if !chunk_text.is_empty() {
                text_parts.push(chunk_text);
            }
            all_segments.extend(chunk_segments);
        }

        tracing::info!(
            ep = self.encoder_ep.kind(),
            audio_ms = (samples.len() as u64) * 1000 / (SAMPLE_RATE as u64),
            elapsed_ms = started.elapsed().as_millis() as u64,
            "Parakeet ONNX transcription complete"
        );

        Ok(Transcript {
            text: text_parts.join(" ").trim().to_owned(),
            segments: all_segments.clone(),
            words: all_segments,
        })
    }

    fn transcribe_chunk(
        &mut self,
        padded_samples: &[f32],
        valid_samples: usize,
        offset_ms: i64,
    ) -> Result<(String, Vec<TranscriptSegment>)> {
        let waveforms = Array2::from_shape_vec((1, padded_samples.len()), padded_samples.to_vec())
            .map_err(|error| eyre!("invalid waveform shape: {error}"))?;
        let waveforms_lens = Array1::from_vec(vec![valid_samples as i64]);

        let (features, features_lens) = {
            let pre_outputs = self
                .preprocessor
                .run(ort::inputs![
                    "waveforms" => TensorRef::from_array_view(&waveforms)
                        .map_err(|e| eyre!("waveforms tensor: {e}"))?,
                    "waveforms_lens" => TensorRef::from_array_view(&waveforms_lens)
                        .map_err(|e| eyre!("waveforms_lens tensor: {e}"))?,
                ])
                .map_err(|e| eyre!("preprocessor inference failed: {e}"))?;

            let features: ArrayD<f32> = pre_outputs[0]
                .try_extract_array::<f32>()
                .map_err(|e| eyre!("extract mel features: {e}"))?
                .to_owned();
            let features_lens: ArrayD<i64> = pre_outputs[1]
                .try_extract_array::<i64>()
                .map_err(|e| eyre!("extract mel lengths: {e}"))?
                .to_owned();
            (features, features_lens)
        };

        let (encoded, encoded_lens) = {
            let enc_outputs = self
                .encoder
                .run(ort::inputs![
                    "audio_signal" => TensorRef::from_array_view(&features)
                        .map_err(|e| eyre!("audio_signal tensor: {e}"))?,
                    "length" => TensorRef::from_array_view(&features_lens)
                        .map_err(|e| eyre!("length tensor: {e}"))?,
                ])
                .map_err(|e| eyre!("encoder inference failed: {e}"))?;

            let encoded: ArrayD<f32> = enc_outputs[0]
                .try_extract_array::<f32>()
                .map_err(|e| eyre!("extract encoder output: {e}"))?
                .to_owned();
            let encoded_lens: ArrayD<i64> = enc_outputs[1]
                .try_extract_array::<i64>()
                .map_err(|e| eyre!("extract encoded_lengths: {e}"))?
                .to_owned();
            (encoded, encoded_lens)
        };

        let enc_len = encoded_lens.iter().copied().next().unwrap_or(0).max(0) as usize;
        let shape = encoded.shape();
        if shape.len() != 3 || enc_len == 0 {
            return Ok((String::new(), Vec::new()));
        }
        let enc_dim = shape[1];
        let enc_time = shape[2].min(enc_len);

        self.greedy_tdt_decode(&encoded, enc_dim, enc_time, offset_ms)
    }

    fn greedy_tdt_decode(
        &mut self,
        encoded: &ArrayD<f32>,
        enc_dim: usize,
        enc_time: usize,
        offset_ms: i64,
    ) -> Result<(String, Vec<TranscriptSegment>)> {
        let mut state1 = Array3::<f32>::zeros((DECODER_LAYERS, 1, DECODER_HIDDEN));
        let mut state2 = Array3::<f32>::zeros((DECODER_LAYERS, 1, DECODER_HIDDEN));
        let mut last_token = self.blank_id as i32;
        let target_len = Array1::from_vec(vec![1_i32]);

        let mut emitted: Vec<(usize, usize)> = Vec::new();
        let mut t = 0_usize;

        while t < enc_time {
            let mut frame = Array3::<f32>::zeros((1, enc_dim, 1));
            for d in 0..enc_dim {
                frame[[0, d, 0]] = encoded[IxDyn(&[0, d, t])];
            }

            let mut symbols_on_step = 0_usize;
            loop {
                let targets = Array2::from_elem((1, 1), last_token);
                let outputs = self
                    .decoder_joint
                    .run(ort::inputs![
                        "encoder_outputs" => TensorRef::from_array_view(&frame)
                            .map_err(|e| eyre!("encoder_outputs tensor: {e}"))?,
                        "targets" => TensorRef::from_array_view(&targets)
                            .map_err(|e| eyre!("targets tensor: {e}"))?,
                        "target_length" => TensorRef::from_array_view(&target_len)
                            .map_err(|e| eyre!("target_length tensor: {e}"))?,
                        "input_states_1" => TensorRef::from_array_view(&state1)
                            .map_err(|e| eyre!("input_states_1 tensor: {e}"))?,
                        "input_states_2" => TensorRef::from_array_view(&state2)
                            .map_err(|e| eyre!("input_states_2 tensor: {e}"))?,
                    ])
                    .map_err(|e| eyre!("decoder_joint inference failed: {e}"))?;

                let logits = outputs[0]
                    .try_extract_array::<f32>()
                    .map_err(|e| eyre!("extract logits: {e}"))?;
                let flat: Vec<f32> = logits.iter().copied().collect();

                let vocab_len = self.vocab.len();
                let (token_id, duration) = decode_tdt_step(&flat, vocab_len, self.blank_id);

                if token_id != self.blank_id {
                    emitted.push((token_id, t));
                    last_token = token_id as i32;
                    // Commit updated LSTM states by name (never silently swallow missing states).
                    let next1 = outputs
                        .get("output_states_1")
                        .or_else(|| outputs.get("output_states_1:0"))
                        .ok_or_else(|| eyre!("decoder_joint missing output_states_1"))?
                        .try_extract_array::<f32>()
                        .map_err(|e| eyre!("extract output_states_1: {e}"))?
                        .to_owned()
                        .into_dimensionality::<ndarray::Ix3>()
                        .map_err(|e| eyre!("output_states_1 shape mismatch: {e}"))?;
                    let next2 = outputs
                        .get("output_states_2")
                        .or_else(|| outputs.get("output_states_2:0"))
                        .ok_or_else(|| eyre!("decoder_joint missing output_states_2"))?
                        .try_extract_array::<f32>()
                        .map_err(|e| eyre!("extract output_states_2: {e}"))?
                        .to_owned()
                        .into_dimensionality::<ndarray::Ix3>()
                        .map_err(|e| eyre!("output_states_2 shape mismatch: {e}"))?;
                    state1 = next1;
                    state2 = next2;
                }

                if duration > 0 {
                    t += duration;
                    break;
                }
                if token_id == self.blank_id {
                    t += 1;
                    break;
                }
                symbols_on_step += 1;
                if symbols_on_step >= MAX_SYMBOLS_PER_STEP {
                    t += 1;
                    break;
                }
            }
        }

        let (text, segments) = detokenize_tokens(&emitted, &self.vocab, offset_ms);
        Ok((text, segments))
    }
}

/// One audio chunk prepared for ONNX inference.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AudioChunk {
    pub(crate) start_sample: usize,
    pub(crate) valid_samples: usize,
    pub(crate) samples: Vec<f32>,
}

/// Splits audio into fixed-size padded windows when `fixed_window` is true (QNN HTP),
/// or bounded variable chunks on DirectML / CPU.
pub(crate) fn partition_chunks(samples: &[f32], fixed_window: bool) -> Vec<AudioChunk> {
    let window = if fixed_window {
        QNN_WINDOW_SAMPLES
    } else {
        MAX_CHUNK_SAMPLES
    };
    partition_chunks_with_window(samples, window, fixed_window)
}

pub(crate) fn partition_chunks_with_window(
    samples: &[f32],
    window: usize,
    pad_to_window: bool,
) -> Vec<AudioChunk> {
    if samples.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < samples.len() {
        let end = (start + window).min(samples.len());
        let valid_samples = end - start;
        let mut buf = samples[start..end].to_vec();
        if pad_to_window && buf.len() < window {
            buf.resize(window, 0.0);
        }
        chunks.push(AudioChunk {
            start_sample: start,
            valid_samples,
            samples: buf,
        });
        start = end;
    }
    chunks
}

/// Parses NeMo / sherpa-onnx `vocab.txt` (`<token> <id>` per line).
pub(crate) fn load_vocab(path: &Path) -> Result<(Vec<String>, usize)> {
    let content = fs::read_to_string(path)
        .wrap_err_with(|| format!("failed to read vocab file {}", path.display()))?;
    parse_vocab(&content)
}

pub(crate) fn parse_vocab(content: &str) -> Result<(Vec<String>, usize)> {
    let mut entries: Vec<(usize, String)> = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            continue;
        }
        let Some((token, id_str)) = trimmed.rsplit_once(' ') else {
            continue;
        };
        let id: usize = id_str
            .parse()
            .wrap_err_with(|| format!("invalid vocab token id in line: {trimmed}"))?;
        entries.push((id, token.to_owned()));
    }
    if entries.is_empty() {
        bail!("vocab.txt contained no tokens");
    }
    let max_id = entries.iter().map(|(id, _)| *id).max().unwrap_or(0);
    let mut vocab = vec![String::new(); max_id + 1];
    let mut blank_id = max_id;
    for (id, token) in entries {
        if token == "<blk>" {
            blank_id = id;
        }
        vocab[id] = token;
    }
    Ok((vocab, blank_id))
}

/// Extracts `(token_id, duration_step)` from a flattened TDT joint output vector.
/// Duration logits occupy every element after `vocab_len` so models with
/// arbitrary duration bin counts decode accurately.
pub(crate) fn decode_tdt_step(flat: &[f32], vocab_len: usize, blank_id: usize) -> (usize, usize) {
    let token_slice = &flat[..vocab_len.min(flat.len())];
    let token_id = argmax(token_slice).unwrap_or(blank_id);
    let duration = if flat.len() > vocab_len {
        argmax(&flat[vocab_len..]).unwrap_or(0)
    } else {
        usize::from(token_id == blank_id)
    };
    (token_id, duration)
}

fn argmax(values: &[f32]) -> Option<usize> {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| idx)
}

/// Converts emitted SentencePiece token IDs + frame indices into clean text and
/// grouped word-level `TranscriptSegment` timestamps (merging subwords at `▁`).
pub(crate) fn detokenize_tokens(
    emitted: &[(usize, usize)],
    vocab: &[String],
    offset_ms: i64,
) -> (String, Vec<TranscriptSegment>) {
    let mut text = String::new();
    let mut words: Vec<TranscriptSegment> = Vec::new();

    for &(token_id, frame) in emitted {
        let Some(piece) = vocab.get(token_id) else {
            continue;
        };
        if piece.is_empty() || piece == "<blk>" || piece == "<unk>" {
            continue;
        }
        let starts_word = piece.starts_with('\u{2581}');
        let cleaned = piece.replace('\u{2581}', " ");
        text.push_str(&cleaned);

        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            continue;
        }
        let start_ms = offset_ms + (frame as i64) * ENCODER_FRAME_MS;
        let end_ms = start_ms + ENCODER_FRAME_MS;
        if starts_word || words.is_empty() {
            words.push(TranscriptSegment {
                text: trimmed.to_owned(),
                start_ms,
                end_ms,
            });
        } else if let Some(last) = words.last_mut() {
            last.text.push_str(trimmed);
            last.end_ms = end_ms;
        }
    }

    (text.trim().to_owned(), words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_vocab_finds_blank_and_orders_ids() {
        let (vocab, blank) = parse_vocab("▁hello 0\n▁world 1\n<blk> 2\n").unwrap();
        assert_eq!(vocab, vec!["▁hello", "▁world", "<blk>"]);
        assert_eq!(blank, 2);
    }

    #[test]
    fn partition_chunks_pads_fixed_windows_for_qnn() {
        let samples = vec![0.5_f32; 1000];
        let qnn_chunks = partition_chunks(&samples, true);
        assert_eq!(qnn_chunks.len(), 1);
        assert_eq!(qnn_chunks[0].valid_samples, 1000);
        assert_eq!(qnn_chunks[0].samples.len(), QNN_WINDOW_SAMPLES);
        assert_eq!(qnn_chunks[0].samples[999], 0.5);
        assert_eq!(qnn_chunks[0].samples[1000], 0.0);

        let dml_chunks = partition_chunks(&samples, false);
        assert_eq!(dml_chunks.len(), 1);
        assert_eq!(dml_chunks[0].samples.len(), 1000);
    }

    #[test]
    fn decode_tdt_step_reads_token_and_duration_bins() {
        // 3 vocab tokens + 5 duration bins
        let logits = [0.1, 2.5, 0.2, -1.0, 0.0, 3.0, 0.5, 0.1];
        let (token, dur) = decode_tdt_step(&logits, 3, 2);
        assert_eq!(token, 1);
        assert_eq!(dur, 2);
    }

    #[test]
    fn detokenize_tokens_replaces_sentencepiece_spaces_and_computes_timestamps() {
        let vocab = vec!["▁hello".into(), "▁world".into(), "!".into(), "<blk>".into()];
        let (text, words) = detokenize_tokens(&[(0, 2), (1, 5), (2, 6)], &vocab, 1000);
        assert_eq!(text, "hello world!");
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "hello");
        assert_eq!(words[0].start_ms, 1000 + 2 * ENCODER_FRAME_MS);
        assert_eq!(words[1].text, "world!");
        assert_eq!(words[1].end_ms, 1000 + 7 * ENCODER_FRAME_MS);
    }
}
