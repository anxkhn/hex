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
    cancel: transcribe_cpp::CancelToken,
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

    pub fn begin_stream(
        &mut self,
        cancel: transcribe_cpp::CancelToken,
    ) -> Result<AppleSpeechStream<'_>> {
        let vocabulary = vocabulary_json();
        let vocab_ptr = vocabulary.as_ref().map_or(ptr::null(), |raw| raw.as_ptr());
        let mut error = ptr::null_mut();
        let stream = unsafe { hex_apple_speech_stream_begin(self.session, vocab_ptr, &mut error) };
        if stream.is_null() {
            return Err(take_error(error));
        }
        Ok(AppleSpeechStream {
            stream,
            cancel,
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
        if self.cancel.is_cancelled() {
            return Err("Apple Speech live stream was cancelled".into());
        }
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
        if self.cancel.is_cancelled() {
            return Err("Apple Speech live stream was cancelled".into());
        }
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
