//! Live typing: write the streaming preview straight into the focused input
//! field while the user is still speaking, instead of waiting until release
//! and pasting from the clipboard.
//!
//! Updates are diffed against what was already typed: the unchanged prefix is
//! kept, only the changed suffix is erased with Backspace and retyped. This
//! makes the text in the target app update in place as the ASR model commits
//! words and the LLM cleans them up, similar to a system input method.
//!
//! Safety: the worker remembers the foreground window from the start of the
//! recording and refuses to inject anything into another window. It also waits
//! while Ctrl/Alt/Shift/Win are physically held, because simulated Backspace
//! or text would be interpreted as shortcuts while a push-to-talk modifier is
//! down.

#[cfg(target_os = "windows")]
mod platform {
    use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender};
    use std::thread;
    use std::time::Duration;

    use enigo::{Direction, Key, Keyboard};
    use log::{debug, warn};
    use tauri::AppHandle;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, VK_CONTROL, VK_LWIN, VK_MENU, VK_RWIN, VK_SHIFT,
    };
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

    use crate::clipboard::with_enigo;

    enum TypingCmd {
        Update(String),
        Finish {
            text: String,
            reply: SyncSender<bool>,
        },
        Cancel,
    }

    /// Cheap cloneable handle to a live typing worker.
    #[derive(Clone)]
    pub(crate) struct LiveTypingHandle {
        tx: Sender<TypingCmd>,
    }

    impl LiveTypingHandle {
        /// Queue the latest text to show in the focused input field.
        pub(crate) fn update(&self, text: &str) {
            let _ = self.tx.send(TypingCmd::Update(text.to_string()));
        }

        /// Replace the typed text with `text` (the final transcript) and wait
        /// for the worker to finish. Returns true when the final text was
        /// written directly, in which case the caller must not paste again.
        pub(crate) fn finish(&self, text: &str) -> bool {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            if self
                .tx
                .send(TypingCmd::Finish {
                    text: text.to_string(),
                    reply: reply_tx,
                })
                .is_err()
            {
                return false;
            }
            reply_rx
                .recv_timeout(Duration::from_secs(4))
                .unwrap_or(false)
        }

        /// Abort live typing and erase whatever was typed (used on cancel).
        pub(crate) fn cancel(&self) {
            let _ = self.tx.send(TypingCmd::Cancel);
        }
    }

    /// Begin live typing into the currently focused window. Returns None when
    /// the foreground window belongs to Handy itself (for example while testing
    /// from Handy's own settings window).
    pub(crate) fn start(app_handle: AppHandle) -> Option<LiveTypingHandle> {
        // SAFETY: GetForegroundWindow/GetWindowThreadProcessId are safe to
        // call with a null output pointer or a valid local out-parameter.
        let target = unsafe {
            let window = GetForegroundWindow();
            if window.is_invalid() {
                return None;
            }
            let mut process_id = 0u32;
            if GetWindowThreadProcessId(window, Some(&mut process_id)) == 0 {
                return None;
            }
            if process_id == std::process::id() {
                debug!("Live typing skipped: foreground window belongs to Handy");
                return None;
            }
            window.0 as isize
        };

        let (tx, rx) = mpsc::channel();
        let spawned = thread::Builder::new()
            .name("live-typing".into())
            .spawn(move || run(app_handle, target, rx));
        if let Err(e) = spawned {
            warn!("Failed to start live typing worker: {}", e);
            return None;
        }
        debug!("Live typing started for target window {}", target);
        Some(LiveTypingHandle { tx })
    }

    fn foreground_window() -> Option<isize> {
        // SAFETY: GetForegroundWindow takes no arguments and returns a handle
        // that is only compared by value.
        let window = unsafe { GetForegroundWindow() };
        if window.is_invalid() {
            None
        } else {
            Some(window.0 as isize)
        }
    }

    fn modifiers_held() -> bool {
        let keys = [VK_CONTROL, VK_MENU, VK_SHIFT, VK_LWIN, VK_RWIN];
        keys.iter().any(|key| {
            // SAFETY: GetAsyncKeyState is safe for any virtual-key code.
            let state = unsafe { GetAsyncKeyState(key.0 as i32) };
            (state as u16 & 0x8000) != 0
        })
    }

    /// Longest common prefix length, counted in Unicode scalar values.
    fn common_prefix_chars(old: &str, new: &str) -> usize {
        old.chars()
            .zip(new.chars())
            .take_while(|(a, b)| a == b)
            .count()
    }

    /// What must be erased and typed to turn `old` into `new`.
    /// Returns the number of UTF-16 code units to delete (one Backspace
    /// removes one UTF-16 code unit in Windows edit controls) and the suffix
    /// to type.
    fn typing_diff(old: &str, new: &str) -> (usize, String) {
        let prefix = common_prefix_chars(old, new);
        let old_chars: Vec<char> = old.chars().collect();
        let delete_units: usize = old_chars[prefix..].iter().map(|c| c.len_utf16()).sum();
        let insert: String = new.chars().skip(prefix).collect();
        (delete_units, insert)
    }

    fn erase(app_handle: &AppHandle, units: usize) -> bool {
        if units == 0 {
            return true;
        }
        let app = app_handle.clone();
        let result = with_enigo(&app, move |enigo| {
            for _ in 0..units {
                enigo
                    .key(Key::Backspace, Direction::Click)
                    .map_err(|e| format!("failed to send Backspace: {}", e))?;
            }
            Ok(())
        });
        if let Err(e) = result {
            warn!("Live typing could not erase text: {}", e);
            false
        } else {
            true
        }
    }

    /// Update the input field from `typed` to `new_text`. Returns false when
    /// input injection failed and live typing should stop.
    fn apply_text(app_handle: &AppHandle, typed: &mut String, new_text: &str) -> bool {
        if typed == new_text {
            return true;
        }
        let (delete_units, insert) = typing_diff(typed, new_text);
        if delete_units > 0 && !erase(app_handle, delete_units) {
            return false;
        }
        if !insert.is_empty() {
            let app = app_handle.clone();
            let text = insert.clone();
            let result = with_enigo(&app, move |enigo| {
                enigo
                    .text(&text)
                    .map_err(|e| format!("failed to type text: {}", e))
            });
            if let Err(e) = result {
                warn!("Live typing could not type text: {}", e);
                return false;
            }
        }
        typed.clear();
        typed.push_str(new_text);
        true
    }

    fn run(app_handle: AppHandle, target: isize, rx: Receiver<TypingCmd>) {
        let mut typed = String::new();
        let mut desired: Option<String> = None;
        let mut finish: Option<(String, SyncSender<bool>)> = None;
        let mut aborted = false;

        loop {
            if aborted {
                desired = None;
                if let Some((_, reply)) = finish.take() {
                    let _ = reply.send(false);
                    break;
                }
            }

            let target_focused = foreground_window() == Some(target);

            if !aborted && !target_focused && (desired.is_some() || finish.is_some()) {
                debug!("Live typing stopped: the target window lost focus");
                aborted = true;
                continue;
            }

            if !aborted && !modifiers_held() {
                if let Some((text, reply)) = finish.take() {
                    let ok = target_focused && apply_text(&app_handle, &mut typed, &text);
                    debug!(
                        "Live typing finished ({} chars typed, success={})",
                        typed.chars().count(),
                        ok
                    );
                    let _ = reply.send(ok);
                    break;
                }
                if let Some(text) = desired.take() {
                    if !apply_text(&app_handle, &mut typed, &text) {
                        aborted = true;
                    }
                }
            }

            let waiting = desired.is_some() || finish.is_some();
            let timeout = if waiting {
                Duration::from_millis(25)
            } else {
                Duration::from_millis(200)
            };

            match rx.recv_timeout(timeout) {
                Ok(TypingCmd::Update(text)) => {
                    if !aborted {
                        desired = Some(text);
                    }
                }
                Ok(TypingCmd::Finish { text, reply }) => {
                    if aborted {
                        let _ = reply.send(false);
                    } else {
                        finish = Some((text, reply));
                    }
                }
                Ok(TypingCmd::Cancel) => {
                    if !aborted && foreground_window() == Some(target) && !modifiers_held() {
                        let units: usize = typed.chars().map(|c| c.len_utf16()).sum();
                        let _ = erase(&app_handle, units);
                    }
                    break;
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        debug!("Live typing worker exited");
    }

    #[cfg(test)]
    mod tests {
        use super::typing_diff;

        #[test]
        fn diff_appends_without_deleting() {
            assert_eq!(typing_diff("你好", "你好，世界"), (0, "，世界".to_string()));
        }

        #[test]
        fn diff_replaces_changed_suffix() {
            assert_eq!(
                typing_diff("今天天汽很好", "今天天气很好。"),
                (3, "气很好。".to_string())
            );
        }

        #[test]
        fn diff_replaces_removed_and_changed_text() {
            assert_eq!(typing_diff("嗯你好", "你好"), (3, "你好".to_string()));
        }

        #[test]
        fn diff_counts_utf16_units_for_backspaces() {
            // 😀 is one scalar value but two UTF-16 code units.
            assert_eq!(typing_diff("😀a", "a"), (3, "a".to_string()));
        }

        #[test]
        fn diff_is_empty_for_equal_text() {
            assert_eq!(typing_diff("你好", "你好"), (0, String::new()));
        }
    }
}

#[cfg(target_os = "windows")]
pub(crate) use platform::{start, LiveTypingHandle};

#[cfg(not(target_os = "windows"))]
pub(crate) struct LiveTypingHandle;

#[cfg(not(target_os = "windows"))]
impl LiveTypingHandle {
    pub(crate) fn update(&self, _text: &str) {}

    pub(crate) fn finish(&self, _text: &str) -> bool {
        false
    }

    pub(crate) fn cancel(&self) {}
}

#[cfg(not(target_os = "windows"))]
pub(crate) fn start(_app_handle: tauri::AppHandle) -> Option<LiveTypingHandle> {
    None
}
