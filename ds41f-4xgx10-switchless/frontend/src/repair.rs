//! Loop Repair: when the loop guard sees the model looping in its reasoning, the front-end ends the reasoning there and the model
//! writes its answer in the same reply (server.rs, `Gen::repair`); on the next turn the looped span is cut out of that turn's reasoning
//! before the model reads it again (`clean_history`). The idea of ending the thinking when a loop is detected is xCreate's (Inferencer:
//! "Thinking Detection ... to stop thinking loops and gracefully continue the response").
//!
//! This module holds the switch (on by default, kept in a small file beside the session table so a dashboard change survives a
//! restart), the counts the dashboard shows, the looped-span detector and the history cleanup for the three request formats.

use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The switch and its counts since the front-end started.
pub struct LoopRepair {
    on: AtomicBool,
    file: Option<PathBuf>,
    /// one change at a time: the file and the switch change together
    set_lock: std::sync::Mutex<()>,
    /// replies whose reasoning was ended at a loop and answered
    pub repaired: AtomicU64,
    /// repaired replies whose answer looped too (ended as without Loop Repair)
    pub still_looped: AtomicU64,
    /// requests whose history had a looped span cut out
    pub cleaned: AtomicU64,
}

impl LoopRepair {
    /// `default_on` unless `file` holds a saved choice.
    pub fn new(default_on: bool, file: Option<PathBuf>) -> LoopRepair {
        let saved = file
            .as_ref()
            .and_then(|f| std::fs::read(f).ok())
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .and_then(|v| v.get("loop_repair").and_then(Value::as_bool));
        LoopRepair {
            on: AtomicBool::new(saved.unwrap_or(default_on)),
            file,
            set_lock: std::sync::Mutex::new(()),
            repaired: AtomicU64::new(0),
            still_looped: AtomicU64::new(0),
            cleaned: AtomicU64::new(0),
        }
    }

    pub fn on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }

    /// Keep the choice in the file (written whole beside, then renamed over it), then set the switch: a choice that could not be
    /// kept is not in force either. One change at a time.
    pub fn set(&self, on: bool) -> Result<(), String> {
        let _one = self.set_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(f) = &self.file {
            let tmp = f.with_extension("json.new");
            std::fs::write(&tmp, json!({"loop_repair": on}).to_string()).map_err(|e| format!("{}: {e}", tmp.display()))?;
            std::fs::rename(&tmp, f).map_err(|e| format!("{}: {e}", f.display()))?;
        }
        self.on.store(on, Ordering::Relaxed);
        Ok(())
    }

    /// What the dashboard shows: the switch and the counts.
    pub fn json(&self) -> Value {
        json!({
            "loop_repair": self.on(),
            "repaired": self.repaired.load(Ordering::Relaxed),
            "still_looped": self.still_looped.load(Ordering::Relaxed),
            "cleaned": self.cleaned.load(Ordering::Relaxed),
        })
    }

    /// With the switch on: cut the looped spans out of the earlier turns' reasoning in a request body of any of the three formats
    /// (chat `messages[].reasoning_content`, Anthropic `messages[].content[]` thinking blocks, Responses `input[]` reasoning items).
    /// Returns how many reasoning texts were cut; counts the request when any was.
    pub fn clean(&self, body: &mut Value) -> usize {
        if !self.on() {
            return 0;
        }
        let n = clean_history(body);
        if n > 0 {
            self.cleaned.fetch_add(1, Ordering::Relaxed);
        }
        n
    }
}

/// Sentences of at least 3 characters: (start, end, the sentence trimmed). A sentence ends at `.`, `!`, `?` (and any run of them) or at a
/// line end, as `[^.!?\n]+(?:[.!?]+|\n+|$)` does.
fn sentences(text: &str) -> Vec<(usize, usize, &str)> {
    let mut out = Vec::new();
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if matches!(b[i], b'.' | b'!' | b'?' | b'\n') {
            i += 1;
            continue;
        }
        let start = i;
        while i < b.len() && !matches!(b[i], b'.' | b'!' | b'?' | b'\n') {
            i += 1;
        }
        if i < b.len() && matches!(b[i], b'.' | b'!' | b'?') {
            while i < b.len() && matches!(b[i], b'.' | b'!' | b'?') {
                i += 1;
            }
        } else {
            while i < b.len() && b[i] == b'\n' {
                i += 1;
            }
        }
        let s = text[start..i].trim();
        if s.chars().count() >= 3 {
            out.push((start, i, s));
        }
    }
    out
}

/// Where a looped span begins in `text` (a byte offset), or None: some sentence occurs at least 8 times, there are at least 12
/// sentences, and from the first loop sentence on, at least 80 % of the rest are loop sentences (the detector the next-turn
/// measurement used: with these spans cut, a turn after a looped one looped 0 times in 100).
pub fn loop_span_start(text: &str) -> Option<usize> {
    let ss = sentences(text);
    if ss.len() < 12 {
        return None;
    }
    let mut counts = std::collections::HashMap::new();
    for (_, _, s) in &ss {
        *counts.entry(*s).or_insert(0usize) += 1;
    }
    let loopy: Vec<bool> = ss.iter().map(|(_, _, s)| counts[s] >= 8).collect();
    if loopy.iter().filter(|&&x| x).count() < 8 {
        return None;
    }
    let mut rest_loopy = loopy.iter().filter(|&&x| x).count();
    for i in 0..ss.len() {
        let rest = ss.len() - i;
        if rest >= 8 && loopy[i] && rest_loopy as f64 >= 0.8 * rest as f64 {
            return Some(ss[i].0);
        }
        if loopy[i] {
            rest_loopy -= 1;
        }
    }
    None
}

/// The text without its looped span (trailing white space trimmed), or None when it has none.
pub fn cut_loop_span(text: &str) -> Option<String> {
    loop_span_start(text).map(|at| text[..at].trim_end().to_string())
}

/// Cut the looped spans out of every assistant turn's reasoning in a request body; returns how many texts were cut.
pub fn clean_history(body: &mut Value) -> usize {
    let mut n = 0;
    let mut cut = |v: &mut Value| {
        if let Some(t) = v.as_str() {
            if let Some(c) = cut_loop_span(t) {
                *v = Value::String(c);
                n += 1;
            }
        }
    };
    if let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) {
        for m in msgs.iter_mut().filter(|m| m.get("role").and_then(Value::as_str) == Some("assistant")) {
            // a continued last message (`prefix`) is the reasoning being written now, never cut
            if m.get("prefix").and_then(Value::as_bool) == Some(true) {
                continue;
            }
            for k in ["reasoning_content", "reasoning"] {
                if let Some(v) = m.get_mut(k) {
                    cut(v);
                }
            }
            if let Some(blocks) = m.get_mut("content").and_then(Value::as_array_mut) {
                for b in blocks.iter_mut().filter(|b| b.get("type").and_then(Value::as_str) == Some("thinking")) {
                    if let Some(v) = b.get_mut("thinking") {
                        cut(v);
                    }
                }
            }
        }
    }
    if let Some(items) = body.get_mut("input").and_then(Value::as_array_mut) {
        for it in items.iter_mut().filter(|i| i.get("type").and_then(Value::as_str) == Some("reasoning")) {
            for k in ["content", "summary"] {
                if let Some(parts) = it.get_mut(k).and_then(Value::as_array_mut) {
                    for p in parts.iter_mut() {
                        if let Some(v) = p.get_mut("text") {
                            cut(v);
                        }
                    }
                }
            }
        }
    }
    n
}

#[cfg(test)]
mod tests {
    /// A choice the file cannot keep is not put in force: the switch stays as it was and the error says why.
    #[test]
    fn a_choice_that_cannot_be_kept_is_not_in_force() {
        let dir = std::env::temp_dir().join(format!("dsfront-repair-set-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("repair.json.new")).unwrap(); // the write beside cannot happen: a directory is there
        let r = super::LoopRepair::new(false, Some(dir.join("repair.json")));
        assert!(r.set(true).is_err());
        assert!(!r.on(), "the switch changed although the choice was not kept");
        let _ = std::fs::remove_dir_all(&dir);
    }

    use super::*;

    fn looped() -> String {
        format!("I checked the worker. The table is ready. The next check is at midnight. {}", "The final answer. ".repeat(30))
    }

    #[test]
    fn a_looped_span_is_found_where_it_begins() {
        let t = looped();
        let at = loop_span_start(&t).expect("a loop");
        assert!(t[at..].trim_start().starts_with("The final answer."), "{}", &t[at..at + 20]);
        assert_eq!(cut_loop_span(&t).unwrap(), "I checked the worker. The table is ready. The next check is at midnight.");
    }

    #[test]
    fn reasoning_without_a_loop_is_left_alone() {
        // a phrase repeated a few times (this model writes "The final answer." 3-10 times in replies that answer) is not a loop span
        let t = format!("Plan the check. {} Then report. Done.", "The final answer. ".repeat(6));
        assert_eq!(loop_span_start(&t), None);
        assert_eq!(loop_span_start("Short."), None);
        let code = (0..40).map(|i| format!("line {i} of the script.\n")).collect::<String>();
        assert_eq!(loop_span_start(&code), None, "many sentences, none repeated");
    }

    #[test]
    fn every_format_is_cleaned_and_nothing_else_changes() {
        let t = looped();
        let mut chat = json!({"messages": [
            {"role": "user", "content": "check"},
            {"role": "assistant", "content": "done", "reasoning_content": t},
            {"role": "assistant", "content": "", "reasoning_content": t, "prefix": true}]});
        assert_eq!(clean_history(&mut chat), 1, "the continued last message is never cut");
        assert!(!chat["messages"][1]["reasoning_content"].as_str().unwrap().contains("The final answer."));
        assert_eq!(chat["messages"][2]["reasoning_content"].as_str().unwrap(), t);
        assert_eq!(chat["messages"][0]["content"], "check");
        let mut anthropic = json!({"messages": [{"role": "assistant", "content": [
            {"type": "thinking", "thinking": t, "signature": "s"}, {"type": "text", "text": "done"}]}]});
        assert_eq!(clean_history(&mut anthropic), 1);
        assert_eq!(anthropic["messages"][0]["content"][1]["text"], "done");
        assert_eq!(anthropic["messages"][0]["content"][0]["signature"], "s");
        let mut responses = json!({"input": [{"type": "reasoning", "content": [{"type": "reasoning_text", "text": t}]},
                                             {"type": "message", "role": "user", "content": "next"}]});
        assert_eq!(clean_history(&mut responses), 1);
        let mut clean = json!({"messages": [{"role": "assistant", "content": "ok", "reasoning_content": "Plan. Do it. Report."}]});
        let before = clean.clone();
        assert_eq!(clean_history(&mut clean), 0);
        assert_eq!(clean, before, "a history without a loop is byte for byte the same");
    }

    #[test]
    fn the_switch_is_kept_in_its_file() {
        let f = std::env::temp_dir().join(format!("dsfront-loop-repair-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&f);
        let r = LoopRepair::new(true, Some(f.clone()));
        assert!(r.on(), "on by default");
        r.set(false).unwrap();
        assert!(!LoopRepair::new(true, Some(f.clone())).on(), "a restart reads the saved choice back");
        let off = LoopRepair::new(true, Some(f.clone()));
        let mut body = json!({"messages": [{"role": "assistant", "reasoning_content": looped()}]});
        assert_eq!(off.clean(&mut body), 0, "off: nothing is cut");
        r.set(true).unwrap();
        let on = LoopRepair::new(false, Some(f.clone()));
        assert!(on.on());
        assert_eq!(on.clean(&mut body), 1);
        assert_eq!(on.json()["cleaned"], 1);
        let _ = std::fs::remove_file(&f);
    }
}
