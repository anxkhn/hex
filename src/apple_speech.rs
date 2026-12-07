use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_float, c_int, c_void};
use std::marker::PhantomData;
use std::ptr;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::transcription::Transcript;
use crate::transcription::engine::Partial;
use color_eyre::eyre::{Result, eyre};
use serde::Deserialize;

const READINESS_CACHE_TTL: Duration = Duration::from_secs(5);

unsafe extern "C" {
    fn hex_apple_speech_ready(locale: *const c_char) -> c_int;
    fn hex_apple_speech_prepare(locale: *const c_char, error: *mut *mut c_char) -> *mut c_void;
    fn hex_apple_speech_transcribe(
        session: *mut c_void,
        samples: *const c_float,
        count: usize,
        vocabulary_json: *const c_char,
        error: *mut *mut c_char,
    ) -> *mut c_char;
    fn hex_apple_speech_stream_begin(
        session: *mut c_void,
        vocabulary_json: *const c_char,
        error: *mut *mut c_char,
    ) -> *mut c_void;
    fn hex_apple_speech_stream_feed(
        stream: *mut c_void,
        samples: *const c_float,
        count: usize,
        error: *mut *mut c_char,
    ) -> c_int;
    fn hex_apple_speech_stream_partial(stream: *mut c_void) -> *mut c_char;
    fn hex_apple_speech_stream_finalize(
        stream: *mut c_void,
        error: *mut *mut c_char,
    ) -> *mut c_char;
    fn hex_apple_speech_stream_cancel(stream: *mut c_void);
    fn hex_apple_speech_stream_release(stream: *mut c_void);
    fn hex_apple_speech_release(session: *mut c_void);
    fn hex_apple_speech_free_string(string: *mut c_char);
}

#[derive(Deserialize)]
struct BridgePartial {
    stable: String,
    tentative: String,
}

pub struct AppleSpeech {
    session: *mut c_void,
    selection: crate::transcription::models::TranscriptionSelection,
}

pub struct AppleSpeechStream<'a> {
    stream: *mut c_void,
    finalized: Option<Transcript>,
    _session: PhantomData<&'a mut AppleSpeech>,
}

#[derive(Default)]
struct ReadinessState {
    active: HashMap<String, usize>,
    cached: HashMap<String, (Instant, Option<bool>)>,
}

fn readiness() -> std::sync::MutexGuard<'static, ReadinessState> {
    static STATE: OnceLock<Mutex<ReadinessState>> = OnceLock::new();
    STATE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}

// The retained Swift actor is safe to move to the dedicated inference thread.
unsafe impl Send for AppleSpeech {}
unsafe impl Send for AppleSpeechStream<'_> {}

impl AppleSpeech {
    pub fn readiness_status(language: &str) -> Option<bool> {
        {
            let state = readiness();
            if state.active.contains_key(language) {
                return Some(true);
            }
            if let Some(&(checked_at, cached)) = state.cached.get(language)
                && checked_at.elapsed() < READINESS_CACHE_TTL
            {
                return cached;
            }
        }
        let ready =
            with_locale(language, |locale| unsafe { hex_apple_speech_ready(locale) }).unwrap_or(-1);
        let status = (ready >= 0).then_some(ready != 0);
        readiness()
            .cached
            .insert(language.to_string(), (Instant::now(), status));
        status
    }

    pub fn is_ready(language: &str) -> bool {
        Self::readiness_status(language).unwrap_or(false)
    }

    pub fn load(selection: &crate::transcription::models::TranscriptionSelection) -> Result<Self> {
        let mut error = ptr::null_mut();
        let session = with_locale(&selection.language, |locale| unsafe {
            hex_apple_speech_prepare(locale, &mut error)
        })?;
        if session.is_null() {
            return Err(take_error(error));
        }
        let mut state = readiness();
        *state.active.entry(selection.language.clone()).or_insert(0) += 1;
        state
            .cached
            .insert(selection.language.clone(), (Instant::now(), Some(true)));
        drop(state);
        Ok(Self {
            session,
            selection: selection.clone(),
        })
    }

    pub fn matches_selection(
        &self,
        selection: &crate::transcription::models::TranscriptionSelection,
    ) -> bool {
        &self.selection == selection
    }

    pub fn can_stream(&self) -> bool {
        std::env::var("HEX_STREAMING").as_deref() != Ok("0")
    }

    pub fn begin_stream(&mut self) -> Result<AppleSpeechStream<'_>> {
        let vocabulary = vocabulary_json();
        let vocab_ptr = vocabulary.as_ref().map_or(ptr::null(), |raw| raw.as_ptr());
        let mut error = ptr::null_mut();
        let stream = unsafe { hex_apple_speech_stream_begin(self.session, vocab_ptr, &mut error) };
        if stream.is_null() {
            return Err(take_error(error));
        }
        Ok(AppleSpeechStream {
            stream,
            finalized: None,
            _session: PhantomData,
        })
    }

    pub fn transcribe(&mut self, samples: &[f32]) -> Result<Transcript> {
        let vocabulary = vocabulary_json();
        let vocab_ptr = vocabulary.as_ref().map_or(ptr::null(), |raw| raw.as_ptr());
        let mut error = ptr::null_mut();
        let json = unsafe {
            hex_apple_speech_transcribe(
                self.session,
                samples.as_ptr(),
                samples.len(),
                vocab_ptr,
                &mut error,
            )
        };
        if json.is_null() {
            return Err(take_error(error));
        }
        let bytes = unsafe { CStr::from_ptr(json) }.to_bytes();
        let decoded = serde_json::from_slice::<Transcript>(bytes).map_err(Into::into);
        unsafe { hex_apple_speech_free_string(json) };
        decoded
    }
}

impl AppleSpeechStream<'_> {
    pub fn feed(&mut self, samples: &[f32]) -> std::result::Result<(), String> {
        if samples.is_empty() {
            return Ok(());
        }
        let mut error = ptr::null_mut();
        let status = unsafe {
            hex_apple_speech_stream_feed(self.stream, samples.as_ptr(), samples.len(), &mut error)
        };
        if status != 0 {
            return Err(take_error(error).to_string());
        }
        Ok(())
    }

    pub fn partial(&self) -> Partial {
        let json = unsafe { hex_apple_speech_stream_partial(self.stream) };
        if json.is_null() {
            return Partial::default();
        }
        let bytes = unsafe { CStr::from_ptr(json) }.to_bytes();
        let parsed = serde_json::from_slice::<BridgePartial>(bytes).ok();
        unsafe { hex_apple_speech_free_string(json) };
        match parsed {
            Some(partial) => Partial {
                stable: partial.stable.trim_start().to_string(),
                tentative: partial.tentative,
            },
            None => Partial::default(),
        }
    }

    pub fn finalize(&mut self) -> std::result::Result<Transcript, String> {
        let mut error = ptr::null_mut();
        let json = unsafe { hex_apple_speech_stream_finalize(self.stream, &mut error) };
        if json.is_null() {
            return Err(take_error(error).to_string());
        }
        let bytes = unsafe { CStr::from_ptr(json) }.to_bytes();
        let decoded = serde_json::from_slice::<Transcript>(bytes).map_err(|err| err.to_string());
        unsafe { hex_apple_speech_free_string(json) };
        let transcript = decoded?;
        self.finalized = Some(transcript.clone());
        Ok(transcript)
    }

    pub fn finalized(&self) -> Option<&Transcript> {
        self.finalized.as_ref()
    }

    #[allow(dead_code)]
    pub fn cancel(&mut self) {
        unsafe { hex_apple_speech_stream_cancel(self.stream) };
    }
}

impl Drop for AppleSpeechStream<'_> {
    fn drop(&mut self) {
        unsafe { hex_apple_speech_stream_release(self.stream) };
    }
}

impl Drop for AppleSpeech {
    fn drop(&mut self) {
        unsafe { hex_apple_speech_release(self.session) };
        let mut state = readiness();
        if let Some(references) = state.active.get_mut(&self.selection.language) {
            if *references > 1 {
                *references -= 1;
            } else {
                state.active.remove(&self.selection.language);
            }
        }
    }
}

fn vocabulary_json() -> Option<CString> {
    let terms = crate::dictation::vocabulary::apple_speech_terms();
    if terms.is_empty() {
        return None;
    }
    let json = serde_json::to_string(&terms).ok()?;
    CString::new(json).ok()
}

fn with_locale<T>(language: &str, operation: impl FnOnce(*const c_char) -> T) -> Result<T> {
    let locale = CString::new(language)?;
    Ok(operation(locale.as_ptr()))
}

fn take_error(error: *mut c_char) -> color_eyre::Report {
    if error.is_null() {
        return eyre!("Apple Speech failed without an error");
    }
    let message = unsafe { CStr::from_ptr(error) }
        .to_string_lossy()
        .into_owned();
    unsafe { hex_apple_speech_free_string(error) };
    eyre!(message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcription::models::{TranscriptionModelId, TranscriptionSelection};

    #[test]
    #[ignore = "requires macOS 26+ Apple Speech assets and HEX_APPLE_SPEECH_WAV (16 kHz mono PCM WAV)"]
    fn live_stream_and_whole_clip_transcribe_speech_wav() {
        let wav_path = std::env::var("HEX_APPLE_SPEECH_WAV")
            .expect("set HEX_APPLE_SPEECH_WAV to a 16 kHz mono PCM WAV");
        let mut reader = hound::WavReader::open(&wav_path).expect("open WAV");
        let samples: Vec<f32> = reader
            .samples::<i16>()
            .map(|sample| sample.expect("wav sample") as f32 / i16::MAX as f32)
            .collect();
        assert!(!samples.is_empty(), "WAV has no samples");

        let selection = TranscriptionSelection {
            model: TranscriptionModelId::AppleSpeech,
            language: "en".into(),
        };

        // Install vocabulary hints before running both paths.
        crate::dictation::vocabulary::apply(
            &[
                crate::dictation::vocabulary::VocabularyEntry {
                    term: "Zorgblax".into(),
                    sounds_like: Vec::new(),
                },
                crate::dictation::vocabulary::VocabularyEntry {
                    term: "Quxify".into(),
                    sounds_like: Vec::new(),
                },
            ],
            crate::dictation::vocabulary::VocabularyBoost::default(),
        );

        // 1. Direct AppleSpeech bridge: live stream + partials + whole-clip.
        let mut speech = AppleSpeech::load(&selection).expect("load Apple Speech");
        assert!(AppleSpeech::is_ready("en"));
        assert!(speech.can_stream());

        let mut stream = speech.begin_stream().expect("begin stream");
        let mut saw_partial = false;
        let mut last_partial = String::new();
        for chunk in samples.chunks(1_600) {
            stream.feed(chunk).expect("feed chunk");
            std::thread::sleep(Duration::from_millis(50));
            let partial = stream.partial();
            let combined = format!("{}{}", partial.stable, partial.tentative);
            if !combined.trim().is_empty() && combined != last_partial {
                saw_partial = true;
                println!(
                    "partial: stable={:?} tentative={:?}",
                    partial.stable, partial.tentative
                );
                last_partial = combined;
            }
        }
        let streamed = stream.finalize().expect("finalize stream");
        println!(
            "stream final: text={:?} segments={}",
            streamed.text,
            streamed.segments.len()
        );
        assert!(
            !streamed.text.trim().is_empty(),
            "stream transcript was empty"
        );
        assert!(saw_partial, "expected at least one non-empty live partial");
        drop(stream);

        let whole = speech.transcribe(&samples).expect("whole-clip transcribe");
        println!(
            "whole-clip: text={:?} segments={}",
            whole.text,
            whole.segments.len()
        );
        assert!(
            !whole.text.trim().is_empty(),
            "whole-clip transcript was empty"
        );

        // 2. Full TranscriptionEngine path: drive_stream -> Source::Stream.
        let warm = crate::transcription::WarmTranscriber::serving(
            crate::transcription::Transcriber::AppleSpeech(speech),
        );
        let engine = crate::transcription::engine::TranscriptionEngine::start(warm)
            .expect("start TranscriptionEngine")
            .with_live_text();
        assert!(engine.streams(), "engine should advertise streaming");

        let mut live = engine.begin().expect("engine.begin() should open stream");
        let mut engine_saw_partial = false;
        for chunk in samples.chunks(1_600) {
            live.feed(chunk);
            std::thread::sleep(Duration::from_millis(50));
            if let Some(p) = live.take_partial()
                && (!p.stable.is_empty() || !p.tentative.is_empty())
            {
                engine_saw_partial = true;
            }
        }
        let sel = selection.clone();
        let outcome = engine
            .finish_with(
                Some(live),
                samples.clone(),
                Box::new(move |model, clip| {
                    model
                        .activate(&sel)
                        .and_then(|transcriber| transcriber.transcribe(clip))
                        .map_err(|error| format!("{error:#}"))
                }),
            )
            .expect("finish_with")
            .wait()
            .expect("wait outcome");
        println!(
            "engine outcome: source={} text={:?}",
            outcome.source.label(),
            outcome.text
        );
        assert_eq!(outcome.source.label(), "stream");
        assert!(engine_saw_partial, "expected live partial from engine");
        assert!(!outcome.text.trim().is_empty());
    }

    #[test]
    #[ignore = "requires macOS 26+ Apple Speech assets, HEX_STREAMING=0, and HEX_APPLE_SPEECH_WAV"]
    fn hex_streaming_zero_falls_back_to_whole_clip() {
        assert_eq!(
            std::env::var("HEX_STREAMING").as_deref(),
            Ok("0"),
            "run this test with HEX_STREAMING=0"
        );
        let wav_path = std::env::var("HEX_APPLE_SPEECH_WAV")
            .expect("set HEX_APPLE_SPEECH_WAV to a 16 kHz mono PCM WAV");
        let mut reader = hound::WavReader::open(&wav_path).expect("open WAV");
        let samples: Vec<f32> = reader
            .samples::<i16>()
            .map(|sample| sample.expect("wav sample") as f32 / i16::MAX as f32)
            .collect();

        let selection = TranscriptionSelection {
            model: TranscriptionModelId::AppleSpeech,
            language: "en".into(),
        };
        let speech = AppleSpeech::load(&selection).expect("load Apple Speech");
        assert!(!speech.can_stream());

        let warm = crate::transcription::WarmTranscriber::serving(
            crate::transcription::Transcriber::AppleSpeech(speech),
        );
        let engine = crate::transcription::engine::TranscriptionEngine::start(warm)
            .expect("start TranscriptionEngine")
            .with_live_text();
        assert!(!engine.streams());
        assert!(engine.begin().is_none());

        let sel = selection.clone();
        let outcome = engine
            .finish_with(
                None,
                samples,
                Box::new(move |model, clip| {
                    model
                        .activate(&sel)
                        .and_then(|transcriber| transcriber.transcribe(clip))
                        .map_err(|error| format!("{error:#}"))
                }),
            )
            .expect("finish_with")
            .wait()
            .expect("wait outcome");
        println!(
            "fallback outcome: source={} text={:?}",
            outcome.source.label(),
            outcome.text
        );
        assert_eq!(outcome.source.label(), "offline");
        assert!(!outcome.text.trim().is_empty());
    }
}
