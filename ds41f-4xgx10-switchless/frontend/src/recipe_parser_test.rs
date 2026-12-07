//! recipe's tool-call parser (vendor/deepseek-recipe src/stream/output_parser.rs) driven through its public StreamProcessor, as
//! its own tests drive it: the model's text fed whole and fed one character at a time (the reference implementation's mock
//! backend), in V4's spelling (`<｜DSML｜parameter`, `tool_calls`) and V4.1's (`<｜DSML｜ parameter`, ` calls`). The vendored
//! crate's own tests do not run in this suite, so the parser's own cases live here.
//!
//! The oracle is DeepSeek's reference parser (ref/encoding/encoding.py `parse_tool_calls` and `decode_dsml_to_arguments`;
//! https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/encoding/encoding.py): a parameter is
//! `name="(.*?)" string="(true|false)">(.*?)<`, its key is written `to_json(key)`, and markup it cannot read raises an error.
//! An error here is a call whose arguments no JSON reader takes (the parser's unreadable marker), never arguments that parse.

use deepseek_recipe::stream::{ChunkGenerator, InferenceChunk, InferenceFinishReason, OutputChunk, ParsingOptions, StreamProcessor};
use futures_util::StreamExt;
use serde_json::{json, Value};

/// A chunk generator whose chunks are recipe's parsed output chunks.
struct Passthrough;

impl ChunkGenerator for Passthrough {
    type Chunk = OutputChunk;

    async fn generate(&mut self, chunk: OutputChunk) -> Vec<OutputChunk> {
        vec![chunk]
    }
}

/// The tool calls recipe's processor makes of the text chunks `pieces` (then a Stop finish): each (name, arguments as written,
/// its deltas and the closing text its end chunk carries).
async fn calls_of(pieces: Vec<String>) -> Vec<(String, String)> {
    let chunks: Vec<InferenceChunk> = pieces.into_iter().map(|content| InferenceChunk::Text { content, token_count: 1 })
        .chain([InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop }]).collect();
    let out: Vec<_> = StreamProcessor::new(Passthrough, ParsingOptions::default()).into_protocol_stream(tokio_stream::iter(chunks)).collect().await;
    let mut calls: Vec<(String, String)> = Vec::new();
    for chunk in out {
        match chunk.expect("the stream succeeds") {
            OutputChunk::ToolCallBegin => calls.push((String::new(), String::new())),
            OutputChunk::ToolCallNamed { tool_name } => calls.last_mut().expect("a call is open").0 = tool_name,
            OutputChunk::ToolCallArgumentsDelta { arguments } | OutputChunk::ToolCallArgumentsEnd { arguments } => calls.last_mut().expect("a call is open").1.push_str(&arguments),
            _ => {}
        }
    }
    calls
}

/// A reply with one tool-call block in V4's spelling or V4.1's: one `invoke` per (tool name, parameters), the parameters written
/// with `<P` for the parameter tag's opener and `</P>` for its closer.
fn block(v41: bool, invokes: &[(&str, &str)]) -> String {
    let d = if v41 { "｜DSML｜ " } else { "｜DSML｜" };
    let calls = if v41 { "calls" } else { "tool_calls" };
    let mut s = format!("Calling.\n\n<{d}{calls}>\n");
    for (name, params) in invokes {
        let params = params.replace("</P>", &format!("</{d}parameter>")).replace("<P", &format!("<{d}parameter"));
        s.push_str(&format!("<{d}invoke name=\"{name}\">\n{params}</{d}invoke>\n"));
    }
    s.push_str(&format!("</{d}{calls}>"));
    s
}

/// Every way a case is read: (label, the calls of `invokes`) in both spellings, each fed whole and one character at a time.
async fn readings(invokes: &[(&str, &str)]) -> Vec<(String, Vec<(String, String)>)> {
    let mut v = Vec::new();
    for v41 in [false, true] {
        let text = block(v41, invokes);
        let spelling = if v41 { "V4.1" } else { "V4" };
        v.push((format!("{spelling} whole"), calls_of(vec![text.clone()]).await));
        v.push((format!("{spelling} by character"), calls_of(text.chars().map(String::from).collect()).await));
    }
    v
}

/// Whether `arguments` are the parser's unreadable marker: closed in the same piece, and no JSON reader takes them.
fn unreadable(arguments: &str) -> bool {
    arguments.ends_with("!}") && serde_json::from_str::<Value>(arguments).is_err()
}

/// A parameter name holding a quote or a backslash is the key as the reference reads and writes it: the name runs up to the
/// literal `" string="`, and the key is written JSON-escaped (`to_json(key)`), so the arguments are byte for byte the reference's
/// `{"a\"b": "v", "C:\\temp": 1}`: never a name cut at its first quote (`{"a": "v", ...}`, valid arguments with a key renamed)
/// and never a key written unescaped (`C:\temp` as `C:<TAB>emp`).
#[tokio::test]
async fn a_parameter_name_with_a_quote_or_a_backslash_is_its_key() {
    let params = "<P name=\"a\"b\" string=\"true\">v</P>\n<P name=\"C:\\temp\" string=\"false\">1</P>\n";
    let reference = r#"{"a\"b": "v", "C:\\temp": 1}"#;
    let mut wrong = Vec::new();
    for (how, calls) in readings(&[("f", params)]).await {
        if calls != vec![("f".to_string(), reference.to_string())] {
            wrong.push(format!("{how}: {calls:?}"));
        }
    }
    assert!(wrong.is_empty(), "the reference writes {reference}:\n{}", wrong.join("\n"));
    assert_eq!(serde_json::from_str::<Value>(reference).unwrap(), json!({"a\"b": "v", "C:\\temp": 1}), "the keys a\"b and C:\\temp");
}

/// A name the parser cannot end where the reference does is unreadable, never renamed: `name="x" string="y" string="true"` is the
/// key `x" string="y` to the reference (its regex backtracks to a later `" string="`), which a streaming reader cannot know at the
/// first one, so the call is unreadable and the call after it comes whole, never the key `x` (`{"x": "v"}`). A tag with no
/// `string` attribute (`name="a">v`) is unreadable too.
#[tokio::test]
async fn a_parameter_name_the_reference_reads_further_is_unreadable_not_renamed() {
    let next = ("g", "<P name=\"q\" string=\"true\">w</P>\n");
    let mut wrong = Vec::new();
    for params in ["<P name=\"x\" string=\"y\" string=\"true\">v</P>\n", "<P name=\"a\">v</P>\n"] {
        for (how, calls) in readings(&[("f", params), next]).await {
            let ok = calls.len() == 2 && calls[0].0 == "f" && unreadable(&calls[0].1) && calls[1] == ("g".to_string(), r#"{"q": "w"}"#.to_string());
            if !ok {
                wrong.push(format!("{params:?} {how}: {calls:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A closing tag inside an `invoke` that is not the invoke's own closer (`</｜DSML｜parameter>` with no parameter open) makes the
/// call unreadable, as the reference raises "Parameter format error" on it; the call after it comes whole, never closed early as
/// valid JSON with the rest dropped (`{"a": ""}` with b gone, or `{}` before any parameter).
#[tokio::test]
async fn a_stray_closer_inside_an_invoke_makes_its_call_unreadable() {
    let next = ("g", "<P name=\"q\" string=\"true\">w</P>\n");
    let mut wrong = Vec::new();
    for params in ["<P name=\"a\" string=\"true\"/></P>\n<P name=\"b\" string=\"true\">x</P>\n", "</P>\n<P name=\"b\" string=\"true\">x</P>\n"] {
        for (how, calls) in readings(&[("f", params), next]).await {
            let ok = calls.len() == 2 && calls[0].0 == "f" && unreadable(&calls[0].1) && calls[1] == ("g".to_string(), r#"{"q": "w"}"#.to_string());
            if !ok {
                wrong.push(format!("{params:?} {how}: {calls:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The parameter stages of the parser's fixes read alike in both spellings, fed
/// whole and one character at a time: whitespace before a self-closing tag's "/>", a tag that cannot be read ending its own
/// call, a value written as an attribute, an empty raw value, spaces and a '>' in a name, and the invoke's own closer.
#[tokio::test]
async fn the_parameter_stages_read_alike_in_both_spellings_whole_and_by_character() {
    let next = ("g", "<P name=\"q\" string=\"true\">w</P>\n");
    let readable: [(&str, &str); 4] = [
        ("<P name=\"path\" string=\"true\"\n/>\n<P name=\"content\" string=\"true\">hello</P>\n", r#"{"path": "", "content": "hello"}"#),
        ("<P name=\"x\" string=\"false\"></P>\n<P name=\"y\" string=\"true\">v</P>\n", r#"{"x": null, "y": "v"}"#),
        ("<P name=\"start date\" string=\"true\">d</P>\n<P name=\"a>b\" string=\"false\">1</P>\n", r#"{"start date": "d", "a>b": 1}"#),
        ("", "{}"),
    ];
    let mut wrong = Vec::new();
    for (params, want) in readable {
        for (how, calls) in readings(&[("f", params), next]).await {
            if calls != vec![("f".to_string(), want.to_string()), ("g".to_string(), r#"{"q": "w"}"#.to_string())] {
                wrong.push(format!("{params:?} {how}: {calls:?}"));
            }
        }
    }
    for params in ["<P name=\"p\" string=\"yes\"/>\n", "<P name=\"p\" string=\"true\" default=\"\"/>\n", "<P data=\"[1,2,3]\" string=\"false\" />\n"] {
        for (how, calls) in readings(&[("f", params), next]).await {
            let ok = calls.len() == 2 && calls[0].0 == "f" && unreadable(&calls[0].1) && calls[1] == ("g".to_string(), r#"{"q": "w"}"#.to_string());
            if !ok {
                wrong.push(format!("{params:?} {how}: {calls:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A value that spells a string attribute is read as DeepSeek's reference reads it, in both
/// spellings, fed whole and one character at a time. In a parameter with its attribute, `" string="true">` inside the value is
/// value text: the value stage ends only at the parameter's closer, as the reference's lazy name stops at the first
/// `" string="true">` and its value runs to `<` before the closer. In a tag with no attribute, the name runs on into the value and
/// ends at the spelled attribute, so the key is `content">a ` and the value `b`: the reference's `name="(.*?)" string="(true|false)">`
/// is DOTALL (ref/encoding-1017/encoding.py `parse_tool_calls`, and V4's ref/encoding/encoding.py alike) and reads the same key,
/// with or without a newline in it.
#[tokio::test]
async fn a_value_that_spells_a_string_attribute_is_read_as_the_reference_reads_it() {
    let next = ("g", "<P name=\"q\" string=\"true\">w</P>\n");
    let cases: [(&str, &str); 3] = [
        ("<P name=\"content\" string=\"true\">a \" string=\"true\">b</P>\n", r#"{"content": "a \" string=\"true\">b"}"#),
        ("<P name=\"content\">a \" string=\"true\">b</P>\n", r#"{"content\">a ": "b"}"#),
        ("<P name=\"content\">a\n\" string=\"true\">b</P>\n", r#"{"content\">a\n": "b"}"#),
    ];
    let mut wrong = Vec::new();
    for (params, want) in cases {
        for (how, calls) in readings(&[("f", params), next]).await {
            if calls != vec![("f".to_string(), want.to_string()), ("g".to_string(), r#"{"q": "w"}"#.to_string())] {
                wrong.push(format!("{params:?} {how}: {calls:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
