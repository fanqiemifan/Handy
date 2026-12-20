//! Live LLM polishing while a streaming recording is still in progress.
//!
//! Streaming ASR emits a flicker-free `committed` prefix plus a volatile
//! `tentative` suffix while the user is still holding the shortcut. This
//! module sends the growing committed prefix to the configured post-processing
//! LLM (throttled, one request in flight at a time) and emits a
//! [`StreamPolishEvent`] pairing the latest cleaned prefix with the raw text
//! that has not been polished yet. The overlay renders that pair in place of
//! the raw preview, so corrections and punctuation appear while the user is
//! still speaking.
//!
//! The final paste is unaffected: when the recording stops, the live session
//! is cancelled and the regular final transcription + post-processing path
//! runs as before.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use log::{debug, warn};
use serde::{Deserialize, Serialize};
use specta::Type;
use tauri::AppHandle;
use tauri_specta::Event;
use tokio::sync::mpsc;
use tokio::task::AbortHandle;
use tokio::time::Instant;

use crate::actions::{post_process_live_partial, PostProcessOutcome};
use crate::live_typing::LiveTypingHandle;
use crate::settings::{AppSettings, OverlayStyle, PostProcessApiFormat};

/// Minimum wall time between two polish requests. Streaming previews can
/// arrive many times per second; the LLM is asked at most this often.
const MIN_REQUEST_INTERVAL: Duration = Duration::from_millis(500);
/// Upper bound for one live polish request. A hung request is abandoned so the
/// next committed prefix can be polished instead of stalling the live preview.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(6);
/// Short fragments would mostly make the model guess punctuation; wait for a
/// couple of characters first.
const MIN_POLISH_CHARS: usize = 2;

/// One live polish result: the cleaned text produced for `input`, and the
/// stable prefix it was requested for.
#[derive(Clone, Debug, Serialize, Deserialize, Type, tauri_specta::Event)]
pub struct StreamPolishEvent {
    /// LLM-cleaned text for the stable prefix it has seen so far.
    pub text: String,
    /// Raw remainder after that prefix (newer committed text plus the volatile
    /// tentative tail), already carrying any separator space the polished
    /// prefix needs. Render directly after `text`.
    pub tail: String,
}

/// A raw preview snapshot from the streaming ASR model.
struct PreviewUpdate {
    committed: String,
    tentative: String,
}

/// A finished live polish request.
struct PolishResult {
    seq: u64,
    /// The committed text the request was sent for.
    input: String,
    /// `None` when the request failed, timed out, or returned no usable text.
    text: Option<String>,
}

/// Handle to a live polish worker for one recording session. Dropping it
/// closes the preview channel, which ends the controller, and aborts any
/// in-flight request.
pub struct LivePolishSession {
    updates: mpsc::UnboundedSender<PreviewUpdate>,
    active_request: Arc<Mutex<Option<AbortHandle>>>,
}

impl LivePolishSession {
    /// Start a live polish worker if the settings can support one.
    ///
    /// Returns `None` when post-processing is disabled, incomplete, or uses
    /// an API format live polishing does not stream (Anthropic).
    pub fn start(
        app_handle: AppHandle,
        settings: AppSettings,
        typer: Option<LiveTypingHandle>,
    ) -> Option<Self> {
        if let Some(reason) = unavailable_reason(&settings) {
            debug!("Live polishing unavailable: {}", reason);
            return None;
        }

        let (updates, rx) = mpsc::unbounded_channel();
        let active_request = Arc::new(Mutex::new(None));
        // Called from the streaming worker thread, which has no Tokio runtime
        // context of its own; Tauri's runtime owns the controller task.
        let _ = tauri::async_runtime::spawn(run(
            app_handle,
            settings,
            rx,
            Arc::clone(&active_request),
            typer,
        ));

        debug!("Live polishing started");
        Some(Self {
            updates,
            active_request,
        })
    }

    /// Feed the latest preview snapshot from the streaming ASR.
    pub fn update(&self, committed: &str, tentative: &str) {
        let _ = self.updates.send(PreviewUpdate {
            committed: committed.to_string(),
            tentative: tentative.to_string(),
        });
    }
}

impl Drop for LivePolishSession {
    fn drop(&mut self) {
        let mut guard = self
            .active_request
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(active) = guard.take() {
            active.abort();
        }
    }
}

/// Why live polishing cannot run for `settings`, or `None` when it can.
///
/// Mirrors the guard checks in `actions::post_process_transcription` without
/// making a request, so an unconfigured post-processor never starts a worker.
pub(crate) fn unavailable_reason(settings: &AppSettings) -> Option<&'static str> {
    if !settings.post_process_enabled {
        return Some("post-processing is disabled");
    }
    // The Live overlay renders streaming previews; with live typing enabled
    // the focused input field shows the text instead, so no overlay is needed.
    if settings.overlay_style != OverlayStyle::Live && !settings.live_typing_enabled {
        return Some("the Live overlay style is required to show polished previews");
    }

    let provider = match settings.active_post_process_provider() {
        Some(provider) => provider,
        None => return Some("no post-processing provider is selected"),
    };

    if provider.api_format != PostProcessApiFormat::OpenAi {
        return Some("live polishing currently supports OpenAI-compatible providers only");
    }

    let model = settings
        .post_process_models
        .get(&provider.id)
        .map(|model| model.trim())
        .unwrap_or_default();
    if model.is_empty() {
        return Some("no post-processing model is selected");
    }

    let Some(prompt_id) = settings.post_process_selected_prompt_id.as_deref() else {
        return Some("no post-processing prompt is selected");
    };
    let Some(prompt) = settings
        .post_process_prompts
        .iter()
        .find(|prompt| prompt.id == prompt_id)
    else {
        return Some("the selected post-processing prompt is missing");
    };
    if prompt.prompt.trim().is_empty() {
        return Some("the selected post-processing prompt is empty");
    }

    None
}

async fn run(
    app_handle: AppHandle,
    settings: AppSettings,
    mut rx: mpsc::UnboundedReceiver<PreviewUpdate>,
    active_request: Arc<Mutex<Option<AbortHandle>>>,
    typer: Option<LiveTypingHandle>,
) {
    let (result_tx, mut result_rx) = mpsc::unbounded_channel::<PolishResult>();
    let mut next_seq: u64 = 0;

    let mut committed = String::new();
    let mut tentative = String::new();
    // Best polished text so far and how many characters of `committed` it
    // replaces. Kept when a newer request is in flight so the overlay never
    // falls back to raw text or shrinks while waiting.
    let mut polished = String::new();
    let mut covered_chars: usize = 0;
    // The committed text of the newest request. Stays set across a failed
    // request so the same input is not retried until new committed text
    // arrives.
    let mut last_requested: Option<String> = None;
    let mut last_request_at: Option<Instant> = None;
    let mut in_flight_seq: Option<u64> = None;

    loop {
        let now = Instant::now();
        let waiting_for_input = in_flight_seq.is_none()
            && needs_request(&committed, last_requested.as_deref())
            && committed.trim().chars().count() >= MIN_POLISH_CHARS;
        let deadline = if waiting_for_input {
            Some(
                last_request_at
                    .map(|at| at + MIN_REQUEST_INTERVAL)
                    .unwrap_or(now),
            )
        } else {
            None
        };

        let timer = async {
            match deadline {
                Some(deadline) => tokio::time::sleep_until(deadline).await,
                None => std::future::pending::<()>().await,
            }
        };

        tokio::select! {
            maybe_update = rx.recv() => {
                let Some(update) = maybe_update else {
                    break;
                };
                let committed_changed = update.committed != committed;
                if committed_changed || update.tentative != tentative {
                    committed = update.committed;
                    tentative = update.tentative;
                    emit_composed(&app_handle, &polished, &committed, &tentative, covered_chars);
                    // Show the best stable text in the input field: the
                    // polished prefix plus the raw committed remainder. The
                    // volatile tentative tail stays out of the input field so
                    // half-recognized words never flicker there; committed
                    // growth appends and each polished result corrects the
                    // stable prefix as the user speaks.
                    if committed_changed {
                        if let Some(typer) = &typer {
                            typer.update(&typing_display(&polished, &committed, covered_chars));
                        }
                    }
                }
            }
            maybe_result = result_rx.recv() => {
                if let Some(result) = maybe_result {
                    // Only the newest request may change what is displayed;
                    // results of an aborted/superseded request are dropped.
                    if in_flight_seq == Some(result.seq) {
                        in_flight_seq = None;
                        let mut guard = active_request
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        guard.take();
                        drop(guard);
                        if apply_result(&result, &committed, &mut polished, &mut covered_chars) {
                            emit_composed(&app_handle, &polished, &committed, &tentative, covered_chars);
                            if let Some(typer) = &typer {
                                typer.update(&typing_display(&polished, &committed, covered_chars));
                            }
                        }
                    }
                }
            }
            _ = timer => {}
        }

        // Start a new request when idle, the committed text changed, and the
        // throttle window has elapsed. While a request is in flight, newer
        // previews only update the raw tail shown after the polished prefix.
        let now = Instant::now();
        let can_start = in_flight_seq.is_none()
            && needs_request(&committed, last_requested.as_deref())
            && committed.trim().chars().count() >= MIN_POLISH_CHARS
            && last_request_at.map_or(true, |at| now.duration_since(at) >= MIN_REQUEST_INTERVAL);

        if can_start {
            let input = committed.clone();
            let input_chars = input.chars().count();
            next_seq = next_seq.wrapping_add(1);
            let seq = next_seq;
            in_flight_seq = Some(seq);
            last_requested = Some(input.clone());
            last_request_at = Some(now);

            debug!("Live polish request {} for {} chars", seq, input_chars);

            let request_settings = settings.clone();
            let result_tx = result_tx.clone();
            let request_input = input.clone();
            let handle = tokio::spawn(async move {
                let outcome = tokio::time::timeout(
                    REQUEST_TIMEOUT,
                    post_process_live_partial(&request_settings, &request_input),
                )
                .await;
                let text = match outcome {
                    Ok(PostProcessOutcome::Done(text)) => Some(text),
                    Ok(PostProcessOutcome::Skipped) => None,
                    Ok(PostProcessOutcome::Failed) => None,
                    Err(_) => {
                        warn!(
                            "Live polish request {} timed out after {:?}",
                            seq, REQUEST_TIMEOUT
                        );
                        None
                    }
                };
                let _ = result_tx.send(PolishResult { seq, input, text });
            });
            *active_request.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle.abort_handle());
        }
    }

    if let Some(active) = active_request
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    {
        active.abort();
    }
}

/// Whether `committed` has new content worth sending to the LLM.
fn needs_request(committed: &str, last_requested: Option<&str>) -> bool {
    !committed.trim().is_empty() && last_requested != Some(committed)
}

/// Apply a finished request to the display state. Returns whether the shown
/// polished prefix changed.
fn apply_result(
    result: &PolishResult,
    committed: &str,
    polished: &mut String,
    covered_chars: &mut usize,
) -> bool {
    let Some(text) = result.text.as_deref() else {
        return false;
    };
    let text = text.trim_end();
    if text.is_empty() {
        return false;
    }
    // The stream's committed text is append-only, so the request's input must
    // still be a prefix of the current committed text. Drop results for a
    // prefix that no longer lines up (defensive; shouldn't happen).
    if !committed.starts_with(&result.input) {
        debug!("Dropping live polish result whose input is not a prefix of the transcript");
        return false;
    }
    let input_chars = result.input.chars().count();
    if input_chars < *covered_chars {
        return false;
    }
    if input_chars == *covered_chars && polished.as_str() == text {
        return false;
    }
    polished.clear();
    polished.push_str(text);
    *covered_chars = input_chars;
    true
}

/// Text for the focused input field: the polished prefix plus the raw
/// committed remainder. Unlike the overlay display it excludes the volatile
/// tentative tail, keeping the input field stable while the model is still
/// deciding those words.
fn typing_display(polished: &str, committed: &str, covered_chars: usize) -> String {
    if polished.is_empty() {
        return committed.to_string();
    }
    format!(
        "{}{}",
        polished,
        compose_tail(polished, committed, "", covered_chars)
    )
}

/// Emit the polished prefix plus the raw remainder, if there is polished text
/// to show. Does nothing before the first successful polish result so the
/// overlay keeps using the raw `StreamTextEvent` preview.
fn emit_composed(
    app_handle: &AppHandle,
    polished: &str,
    committed: &str,
    tentative: &str,
    covered_chars: usize,
) {
    if polished.is_empty() {
        return;
    }
    let tail = compose_tail(polished, committed, tentative, covered_chars);
    let _ = StreamPolishEvent {
        text: polished.to_string(),
        tail,
    }
    .emit(app_handle);
}

/// Build the raw tail that follows `polished`: whatever part of `committed`
/// the polish did not cover, followed by the volatile `tentative` text. A
/// single separating space is inserted only where the two sides need one.
fn compose_tail(polished: &str, committed: &str, tentative: &str, covered_chars: usize) -> String {
    let remainder: String = committed.chars().skip(covered_chars).collect();
    let mut tail = remainder;
    if !tail.is_empty() && !tentative.is_empty() {
        if should_insert_space(&tail, tentative) {
            tail.push(' ');
        }
        tail.push_str(tentative);
    } else if tail.is_empty() {
        tail.push_str(tentative);
    }
    if !tail.is_empty() && should_insert_space(polished, &tail) {
        tail.insert(0, ' ');
    }
    tail
}

/// Insert a space between two pieces only when joining them without one would
/// glue two Latin words (or punctuation) together. CJK boundaries stay tight.
fn should_insert_space(left: &str, right: &str) -> bool {
    let Some(left_char) = left.chars().last() else {
        return false;
    };
    let Some(right_char) = right.chars().next() else {
        return false;
    };
    if left_char.is_whitespace() || right_char.is_whitespace() {
        return false;
    }
    if is_cjk(left_char) || is_cjk(right_char) {
        return false;
    }
    true
}

fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF // Hiragana / Katakana
            | 0x3400..=0x4DBF // CJK Extension A
            | 0x4E00..=0x9FFF // CJK Unified Ideographs
            | 0xAC00..=0xD7AF // Hangul Syllables
            | 0x20000..=0x2A6DF // CJK Extension B
    )
}

/// Processes a live polished prefix in tests without an AppHandle.
#[cfg(test)]
fn compose_event(
    polished: &str,
    committed: &str,
    tentative: &str,
    covered_chars: usize,
) -> Option<(String, String)> {
    if polished.is_empty() {
        return None;
    }
    Some((
        polished.to_string(),
        compose_tail(polished, committed, tentative, covered_chars),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_keeps_uncovered_committed_and_tentative_text() {
        assert_eq!(
            compose_tail("Hello, world.", "Hello world next", "words", 12),
            " next words"
        );
    }

    #[test]
    fn tail_adds_space_only_between_latin_boundaries() {
        assert_eq!(compose_tail("Hello", "Hello world", "", 5), " world");
        assert_eq!(compose_tail("hello,", "hello,world", "", 6), " world");
        assert_eq!(compose_tail("你好。", "你好。世界", "", 3), "世界");
        assert_eq!(compose_tail("你好", "你好世界", "今天", 2), "世界今天");
    }

    #[test]
    fn tail_does_not_double_an_existing_space() {
        assert_eq!(compose_tail("Hello", "Hello  next", "", 5), "  next");
        assert_eq!(compose_tail("Hello ", "Hello  next", "", 6), " next");
    }

    #[test]
    fn polished_prefix_is_paired_with_raw_suffix() {
        assert_eq!(
            compose_event("Hello, world.", "Hello world next", "words", 12),
            Some(("Hello, world.".to_string(), " next words".to_string()))
        );
    }

    #[test]
    fn no_event_before_the_first_polished_result() {
        assert_eq!(compose_event("", "hello", "world", 0), None);
    }

    #[test]
    fn result_replaces_prefix_and_ignores_non_prefix_or_shorter_inputs() {
        let result = PolishResult {
            seq: 1,
            input: "hello world".to_string(),
            text: Some("Hello, world.".to_string()),
        };
        let mut polished = String::new();
        let mut covered = 0;
        assert!(apply_result(
            &result,
            "hello world again",
            &mut polished,
            &mut covered
        ));
        assert_eq!(polished, "Hello, world.");
        assert_eq!(covered, 11);

        // A result whose input no longer lines up is dropped.
        let stale = PolishResult {
            seq: 2,
            input: "hello there".to_string(),
            text: Some("Hello there.".to_string()),
        };
        assert!(!apply_result(
            &stale,
            "hello world again",
            &mut polished,
            &mut covered
        ));
        assert_eq!(polished, "Hello, world.");

        // A shorter prefix does not shrink the displayed polish.
        let shorter = PolishResult {
            seq: 3,
            input: "hello".to_string(),
            text: Some("Hello.".to_string()),
        };
        assert!(!apply_result(
            &shorter,
            "hello world again",
            &mut polished,
            &mut covered
        ));
        assert_eq!(covered, 11);
    }

    #[test]
    fn empty_or_failed_results_leave_polish_unchanged() {
        let mut polished = "Hello.".to_string();
        let mut covered = 6;
        for text in [None, Some("   ".to_string())] {
            let result = PolishResult {
                seq: 1,
                input: "hello".to_string(),
                text,
            };
            assert!(!apply_result(
                &result,
                "hello world",
                &mut polished,
                &mut covered
            ));
            assert_eq!(polished, "Hello.");
            assert_eq!(covered, 6);
        }
    }

    #[test]
    fn needs_request_only_for_new_committed_text() {
        assert!(!needs_request("", None));
        assert!(!needs_request("   ", None));
        assert!(needs_request("你好", None));
        assert!(!needs_request("你好", Some("你好")));
        assert!(needs_request("你好世界", Some("你好")));
    }

    /// Settings that pass the live-polish guards.
    fn configured_settings() -> AppSettings {
        let mut settings = crate::settings::get_default_settings();
        settings.post_process_enabled = true;
        settings.overlay_style = OverlayStyle::Live;
        let provider_id = settings.post_process_provider_id.clone();
        settings
            .post_process_models
            .insert(provider_id, "model".to_string());
        settings.post_process_selected_prompt_id =
            settings.post_process_prompts.first().map(|p| p.id.clone());
        settings
    }

    #[test]
    fn unavailable_reason_reports_missing_configuration() {
        let mut settings = configured_settings();
        assert_eq!(unavailable_reason(&settings), None);

        settings.post_process_enabled = false;
        assert!(unavailable_reason(&settings).is_some());

        let mut settings = configured_settings();
        settings.post_process_models.clear();
        assert!(unavailable_reason(&settings).is_some());

        let mut settings = configured_settings();
        settings.post_process_selected_prompt_id = None;
        assert!(unavailable_reason(&settings).is_some());

        let mut settings = configured_settings();
        settings.overlay_style = OverlayStyle::Minimal;
        assert!(unavailable_reason(&settings).is_some());
    }

    #[test]
    fn live_typing_allows_live_polish_without_overlay() {
        let mut settings = configured_settings();
        settings.overlay_style = OverlayStyle::None;
        settings.live_typing_enabled = true;
        assert_eq!(unavailable_reason(&settings), None);
    }

    #[test]
    fn unavailable_reason_rejects_anthropic_format() {
        let mut settings = configured_settings();
        let provider_id = settings.post_process_provider_id.clone();
        if let Some(provider) = settings
            .post_process_providers
            .iter_mut()
            .find(|provider| provider.id == provider_id)
        {
            provider.api_format = PostProcessApiFormat::Anthropic;
        }
        assert!(unavailable_reason(&settings).is_some());
    }
}
