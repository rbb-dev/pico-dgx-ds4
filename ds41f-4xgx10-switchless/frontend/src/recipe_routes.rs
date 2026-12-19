//! Anthropic's /v1/messages (with /v1/messages/count_tokens) and OpenAI's /v1/responses, through DeepSeek's deepseek-recipe
//! (github.com/deepseek-ai/deepseek-recipe, MIT; the DeepSeek-V4.1-Flash-1017 model card names it for production use).
//! recipe converts the request and renders its prompt, and its stream processor turns the reply's text into the
//! protocol's events or whole response. Everything between is the chat route's: the session table and its prefix reuse,
//! the gate, the engine, stop strings, the loop guard, images through the media worker, the dashboard.
//!
//! recipe renders DeepSeek-V4.1-Flash-1017's format (`--encoding 1017`, the served one): on every request shape our clients
//! send, its prompt is byte for byte the chat route's for the same conversation, so a conversation is the same prompt and
//! finds the same cached prefix whichever route it comes by.
//!
//! This file adds: the served name and the older engine's names, sampling defaults, the image placeholder,
//! special ranges, Python-style numbers in tool arguments, the engine's usage and each protocol's errors.

use super::*;
use deepseek_recipe::anthropic::MessagesRequest;
use deepseek_recipe::openai::{ChatCompletionRequest, ResponsesRequest};
use deepseek_recipe::request::{ConversationRequest, ConversionError, ConversionOptions, ModelVersion, ProtocolRequest, WebSearchBehavior};
use deepseek_recipe::response::{Accumulate, ProtocolResponse};
use deepseek_recipe::stream::{ChunkGenerator, FinishReason, InferenceChunk, InferenceFinishReason, OutputChunk, PromptUsage, StreamProcessor, ThinkingInitialStage, TokenLogprob};
use deepseek_recipe_core::multimodal::ImageSource;
use deepseek_recipe_core::special_tokens::SpecialTokensMap;
use deepseek_recipe_encoding::dsv41::DeepseekV41Encoding;
use deepseek_recipe_encoding::PromptEncoding;
use futures_util::StreamExt;
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicU64};

/// How long a text request's stream waits for the engine's first event before its headers go (`Gen::refused_at_start`). The engine
/// answers a request it will not run (a prompt past what it holds, a value out of range, its stop) within milliseconds of the SUBMIT,
/// before any prefill: inside this bound that answer is the HTTP status (400, or 503 with Retry-After), which clients act on, where an
/// error event inside a 200 stream is not retried. A request that runs opens its stream at its first tokens, not later; one that waits
/// (its turn, a window, a long prefill) opens it at the bound, and the stream's keep-alive covers the rest.
pub(crate) const FIRST_EVENT_WAIT: Duration = Duration::from_secs(1);

/// The protocol a route speaks, for its ids and its error bodies.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Api {
    Messages,
    Responses,
    /// OpenAI's chat completions (/v1/chat/completions)
    Chat,
}

type ChunkOf<T> = <<<T as ProtocolRequest>::Response as ProtocolResponse>::ChunkGenerator as ChunkGenerator>::Chunk;

pub(super) async fn messages(State(app): State<Arc<App>>, headers: HeaderMap, body: axum::body::Body) -> Response {
    read_then_serve::<MessagesRequest>(app, headers, body, Api::Messages).await
}

pub(super) async fn responses(State(app): State<Arc<App>>, headers: HeaderMap, body: axum::body::Body) -> Response {
    read_then_serve::<ResponsesRequest>(app, headers, body, Api::Responses).await
}

pub(super) async fn chat(State(app): State<Arc<App>>, headers: HeaderMap, body: axum::body::Body) -> Response {
    read_then_serve::<ChatCompletionRequest>(app, headers, body, Api::Chat).await
}

/// A body that stopped arriving (--body-idle-s with no byte): the request ends 408.
const BODY_STALLED: &str = "the request body stopped arriving";
/// A body that came under --body-min-kib-s over a --body-idle-s: the request ends 408.
const BODY_SLOW: &str = "the request body came too slowly";

/// Whether image requests run under a memory lease here: the engine speaks protocol 9 and the engine encodes (the pulled path).
fn lend_on(app: &App) -> bool {
    app.engine.speaks_lease() && app.cfg.vision == crate::vision::VisionKind::Engine && app.cfg.image_addr().is_some()
}

/// The body read (within --max-body-mb), with its lease when it has image parts: a body over T_read (the engine's
/// window x 6 B: more than its window as text) is staged before it is read, its upload waiting in the client's socket until the
/// grant; any other is read first and staged only when its byte scan finds image parts, before it is parsed. A text request never
/// takes a lease.
async fn read_then_serve<T>(app: Arc<App>, headers: HeaderMap, body: axum::body::Body, api: Api) -> Response
where
    T: ProtocolRequest + DeserializeOwned + 'static,
    ChunkOf<T>: Serialize + Send,
{
    if check_auth(&app, &headers).is_err() {
        return api_error(api, StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key");
    }
    // a lease past the engine's largest is the request's own error (400); one the engine could not lend now, or never answered, 503
    let refused = |e: String| {
        if crate::vision::is_too_large(&e) {
            api_error(api, StatusCode::PAYLOAD_TOO_LARGE, "invalid_request_error", e)
        } else if crate::vision::is_request_error(&e) {
            api_error(api, StatusCode::BAD_REQUEST, "invalid_request_error", e)
        } else {
            api_error(api, StatusCode::SERVICE_UNAVAILABLE, "server_error", e)
        }
    };
    let mut lease: Option<Arc<crate::lease::Lease>> = None;
    let t_read = app.engine.info().map_or(u64::MAX, |i| i.max_context as u64 * crate::lease::BODY_BYTES_A_TOKEN);
    // with leases, the body is read piece by piece, its lease following the bytes that came: once they pass T_read (the engine's
    // window x 6 B: more than its window as text) the lease covers them up to the next BODY_STEP before more is kept, so a body
    // declared large that does not come holds nothing, and one that stops coming for --body-idle-s ends (408) with its lease
    // a declared length over the limit is refused before a byte of it is read or leased
    if headers.get(axum::http::header::CONTENT_LENGTH).and_then(|v| v.to_str().ok()?.parse::<u64>().ok()).is_some_and(|n| n > app.cfg.max_body_bytes as u64) {
        return api_error(api, StatusCode::PAYLOAD_TOO_LARGE, "invalid_request_error", format!("the request body is over {} bytes", app.cfg.max_body_bytes));
    }
    let read = if lend_on(&app) {
        let (max, idle, min_rate) = (app.cfg.max_body_bytes, app.cfg.body_idle, app.cfg.body_min_rate);
        let (mut stream, mut buf, mut covered) = (body.into_data_stream(), Vec::new(), 0u64);
        // when the current measure began, and the bytes then: every body must send at least `min_rate` a second over each `idle`
        // (one rule for every body: a drip under the idle bound holds neither a lease nor up to T_read of the front-end's memory).
        // The front-end's own waits for a grant are not the client's: the measure starts again after every ask
        let mut window = (std::time::Instant::now(), 0u64);
        let mut out = Ok(());
        loop {
            let piece = match tokio::time::timeout(idle, stream.next()).await {
                Err(_) => {
                    out = Err(format!("{BODY_STALLED} for {} s", idle.as_secs()));
                    break;
                }
                Ok(None) => break,
                Ok(Some(Err(e))) => {
                    out = Err(e.to_string());
                    break;
                }
                Ok(Some(Ok(p))) => p,
            };
            let have = (buf.len() + piece.len()) as u64;
            if have > max as u64 {
                out = Err(format!("length limit exceeded: the request body is over {max} bytes"));
                break;
            }
            let (t0, at) = window;
            let took = t0.elapsed();
            if min_rate > 0 && took >= idle {
                if ((have - at) as f64) < min_rate as f64 * took.as_secs_f64() {
                    out = Err(format!("{BODY_SLOW}: {} bytes in {:.0} s, under {} KiB/s", have - at, took.as_secs_f64(), min_rate >> 10));
                    break;
                }
                window = (std::time::Instant::now(), have);
            }
            if have > t_read && have > covered {
                let want = have.div_ceil(crate::lease::BODY_STEP).saturating_mul(crate::lease::BODY_STEP).min(max as u64);
                let asked = if let Some(l) = lease.clone() {
                    l.ask(Some(crate::lease::BODY_COPIES * want), None, None).await
                } else {
                    match crate::lease::Lease::open(&app.engine, crate::lease::BODY_COPIES * want).await {
                        Ok(l) => {
                            lease = Some(l);
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                };
                if let Err(e) = asked {
                    return refused(e);
                }
                covered = want;
                window = (std::time::Instant::now(), have); // the ask's wait was the front-end's, not the client's
            }
            buf.extend_from_slice(&piece);
        }
        out.map(|()| Bytes::from(buf))
    } else {
        axum::body::to_bytes(body, app.cfg.max_body_bytes).await.map_err(|e| {
            let too_large = std::error::Error::source(&e).is_some_and(|s| s.to_string().contains("length limit")) || e.to_string().contains("length limit");
            if too_large { "length limit exceeded".to_string() } else { e.to_string() }
        })
    };
    let body = match read {
        Ok(b) => b,
        Err(e) => {
            // over the limit, or the client gone mid-upload: the lease (if any) is closed as it drops
            let too_large = e.contains("length limit");
            return if too_large {
                api_error(api, StatusCode::PAYLOAD_TOO_LARGE, "invalid_request_error", format!("the request body is over {} bytes", app.cfg.max_body_bytes))
            } else if e.starts_with(BODY_STALLED) || e.starts_with(BODY_SLOW) {
                // DeepSeek's 408 Request Timeout: the upload was too slow
                api_error(api, StatusCode::REQUEST_TIMEOUT, "invalid_request_error", e)
            } else {
                api_error(api, StatusCode::BAD_REQUEST, "invalid_request_error", format!("the request body could not be read: {e}"))
            };
        }
    };
    if lease.is_none() && lend_on(&app) {
        let big = body.len() > BIG_BODY;
        let scan = body.clone();
        if off_runtime(big, move || crate::lease::has_image_parts(&scan)).await {
            match crate::lease::Lease::open(&app.engine, crate::lease::BODY_COPIES * body.len() as u64).await {
                Ok(l) => lease = Some(l),
                Err(e) => return refused(e),
            }
        }
    }
    let leased = lease.is_some();
    let reply = serve::<T>(app, headers, body, api, lease).await;
    if leased { crate::memory::trim_after_reply(reply) } else { reply }
}

/// Anthropic's token count: the prompt the request would render, tokenised (an image counts as its one placeholder: its
/// rows are known only once the media worker has read it).
pub(super) async fn count_tokens(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    let api = Api::Messages;
    if check_auth(&app, &headers).is_err() {
        return api_error(api, StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key");
    }
    let (cr, _) = match convert::<MessagesRequest>(&app.cfg, &body, &app.repair, Api::Messages) {
        Ok(c) => c,
        Err(r) => return api_error(api, r.0, &r.1, r.2),
    };
    let (prompt, images) = match render(&cr, &app.tok) {
        Ok(r) => r,
        Err(e) => return api_error(api, e.0, &e.1, e.2),
    };
    // the same image limits as /v1/messages: their number on the way they would go, DeepSeek's limits on the inline ones
    if !images.is_empty() && app.cfg.image_addr().is_some() {
        let shown = match crate::server::too_many_images(&app, images.len()) {
            Some(e) => Err(e),
            None => off_runtime(body.len() > BIG_BODY, move || crate::vision::check_inline(&images)).await,
        };
        if let Err(e) = shown {
            return api_error(api, StatusCode::BAD_REQUEST, "invalid_request_error", e);
        }
    }
    let app2 = app.clone();
    match tokio::task::spawn_blocking(move || app2.tok.encode_checked_parallel(&prompt.text, &prompt.ranges, app2.cfg.tokenize_threads).len()).await {
        Ok(n) => (StatusCode::OK, [("content-type", "application/json")], json!({"input_tokens": n}).to_string()).into_response(),
        Err(e) => api_error(api, StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()),
    }
}

/// The request as recipe converts it, with what the conversion does not carry: the served name (and whether it asked
/// for the ablit path), the dashboard's key label, the sampling as this server sets it, and the body for --dump-dir.
struct Asked {
    model: String,
    ablit: Option<u8>,
    key_label: String,
    temperature: f32,
    top_p: f32,
    /// The reply's log-probabilities asked for: how many alternatives a token (0 to 20)
    logprobs: Option<u32>,
    dump: Value,
    single_call: bool,
}

/// recipe's conversion settings for this server: its served names, its thinking default and reply cap; a server-side
/// web search tool (which this server does not run) is dropped from the request rather than refused; the image token spelled as
/// this checkpoint's tokenizer spells id 129264 (`IMAGE_PLACEHOLDER`; recipe's default spelling, `<｜image｜>`, is not in it).
fn options(cfg: &ServerConfig) -> ConversionOptions {
    let aliases = cfg.effective_ablit_aliases();
    let mut names = vec![(cfg.model_name.clone(), ModelVersion::DeepseekV41Flash)];
    for suffix in &aliases {
        names.push((format!("{}-{suffix}", cfg.model_name), ModelVersion::DeepseekV41Flash));
    }
    // the older engine's names, which `resolve_model` lets through under the name sent
    let has_ablit = aliases.iter().any(|&s| s == "ablit");
    names.extend(crate::served::legacy_names(&cfg.model_name, has_ablit).into_iter().map(|(n, _)| (n, ModelVersion::DeepseekV41Flash)));
    ConversionOptions::new()
        .with_model_versions_by_name(names)
        .with_default_thinking_mode(cfg.default_thinking)
        .with_thinking_max_tokens_upper_bound(cfg.max_tokens_cap)
        .with_non_thinking_max_tokens_upper_bound(cfg.max_tokens_cap)
        .with_messages_web_search(WebSearchBehavior::Drop)
        .with_responses_web_search(WebSearchBehavior::Drop)
        .with_special_tokens(SpecialTokensMap { image: crate::encoding::IMAGE_PLACEHOLDER.into(), ..Default::default() })
}

/// Whether the client turned parallel tool calls off, read as written (recipe 0.2.0 drops the
/// field). OpenAI (developers.openai.com function-calling): `parallel_tool_calls: false`
/// means zero or one call. Anthropic (platform.claude.com parallel-tool-use):
/// `tool_choice.disable_parallel_tool_use: true` means at most one call under `auto`, exactly
/// one under `any` or `tool`. Only a literal `false` (OpenAI) or `true` (Anthropic) counts.
fn switch_off(api: Api, r: &serde_json::Map<String, Value>) -> bool {
    match api {
        Api::Messages => r.get("tool_choice").and_then(|c| c.get("disable_parallel_tool_use")) == Some(&Value::Bool(true)),
        Api::Chat | Api::Responses => r.get("parallel_tool_calls") == Some(&Value::Bool(false)),
    }
}

fn convert<T: ProtocolRequest + DeserializeOwned>(
    cfg: &ServerConfig,
    body: &[u8],
    repair: &crate::repair::LoopRepair,
    api: Api,
) -> Result<(ConversationRequest, Asked), ApiError> {
    let bad = |m: String| ApiError(StatusCode::BAD_REQUEST, "invalid_request_error".into(), m);
    let mut req: Value = serde_json::from_slice(body).map_err(|e| bad(format!("invalid JSON: {e}")))?;
    // Loop Repair: looped spans of earlier turns' reasoning (thinking blocks, reasoning items) are cut before the model reads them
    repair.clean(&mut req);
    let r = req.as_object().ok_or_else(|| bad("the request body must be a JSON object".into()))?;
    // Any `model` runs on the served name, as on the chat route; `{name}-ablit` takes the ablated path.
    let (model, ablit) = resolve_model(cfg, r.get("model"));
    let key_label = key_label(r.get("user").or_else(|| r.get("metadata").and_then(|m| m.get("user_id"))));
    let fnum = |k: &str| r.get(k).filter(|v| !v.is_null()).map(|v| num_f64(v).ok_or(format!("{k} must be a number"))).transpose();
    let asked_temperature = fnum("temperature").map_err(bad)?;
    let asked_top_p = fnum("top_p").map_err(bad)?;
    // OpenAI's Responses API: `include` names the output text's log-probabilities
    let include_logprobs = r.get("include").and_then(Value::as_array).is_some_and(|i| i.iter().any(|v| v.as_str() == Some("message.output_text.logprobs")));
    let single_call = switch_off(api, r);
    let dump = if cfg.dump_dir.is_some() { req.clone() } else { Value::Null };
    req.as_object_mut().unwrap().insert("model".into(), json!(model));
    let typed: T = serde_json::from_value(req).map_err(|e| bad(format!("invalid request body: {e}")))?;
    let cr = typed.convert(options(cfg)).map_err(|e: ConversionError| {
        let status = StatusCode::from_u16(e.status_code()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let r = e.into_error_response();
        ApiError(status, r.error.r#type, r.error.message)
    })?;
    let mut cr = cr;
    numbers_as_python_writes_them(&mut cr);
    if api == Api::Chat && lone_reasoning_prefix(&cr) {
        return Err(bad("a prefix that continues a reasoning needs a message before it: the template renders no reasoning for the first message".into()));
    }
    // The sampling the engine runs is DeepSeek's for this model, as recipe resolves it (recipe has already refused a temperature
    // outside [0, 2] and a top_p outside (0, 1], DeepSeek's documented ranges, with its 400s): with thinking on the temperature is
    // 1.0 whatever the request names, and top_p is raised to 0.95 at least; with thinking off top_p is 1.0 and the temperature the
    // request's (0 is greedy). A value the mode ignores is accepted, not refused, as DeepSeek's API accepts it. Where the request
    // names none, the server's defaults go in first. The Responses object echoes what the request named (recipe's echo).
    let (thinking, tools) = (cr.conversation.thinking_mode, cr.parsing_options.parse_tool_calls);
    let temperature = if thinking { cr.inference_options.temperature.unwrap_or(1.0) } else { asked_temperature.map_or(cfg.default_temperature, |t| t as f32) };
    let top_p = cr.model_version.resolve_top_p(Some(asked_top_p.map_or(cfg.default_top_p, |p| p as f32)), thinking, tools);
    // log-probabilities (recipe has checked the ranges: top_logprobs 0 to 20, on chat only with logprobs true). Chat: `logprobs`.
    // Responses: `include`, or alternatives asked for; a bare top_logprobs of 0, OpenAI's default, asks for none. Anthropic has none.
    let io = &cr.inference_options;
    let on = match api {
        Api::Chat => io.logprobs,
        Api::Responses => include_logprobs || io.top_logprobs.is_some_and(|n| n > 0),
        Api::Messages => false,
    };
    let logprobs = on.then(|| io.top_logprobs.unwrap_or(0) as u32);
    Ok((cr, Asked { model, ablit, key_label, temperature, top_p, logprobs, dump, single_call }))
}

/// A chat prefix that starts in the reasoning with nothing rendered before it, judged on recipe's own conversion: its parser starts in
/// the reasoning (the last message an assistant prefix whose content is empty: ReasoningContinuation with a reasoning, ReasoningStart
/// with none or an empty one), while its V4.1 template renders the first message's reasoning not at all and closes it (`<｜Assistant｜></think>`;
/// deepseek-recipe-encoding 0.2.0 dsv41.rs `renders_reasoning = thinking_mode && index > 0 && ...`): served, the client's reasoning
/// would be dropped and the model's answer read back as reasoning. The prefix is rendered first when it is recipe's only message and the
/// template inserts no system message before it, which it does for a JSON response format or a tool prompt (dsv41.rs
/// `render_conversation`; recipe itself refuses tools and json_object with a prefix). Judged after the conversion, the content is
/// empty exactly as recipe reads it (text parts joined, refusal parts taken out by chat_prepass, an empty system message dropped)
/// and a json_schema request, whose inserted system message puts the prefix second, is taken.
fn lone_reasoning_prefix(cr: &ConversationRequest) -> bool {
    use deepseek_recipe_core::conversation::ResponseFormat;
    let c = &cr.conversation;
    let system_inserted = matches!(c.response_format, ResponseFormat::JsonObject | ResponseFormat::JsonSchema(_))
        || (c.tool_choice != deepseek_recipe_core::tools::ToolChoice::None && !c.tools.is_empty());
    // the prefix itself is asked for: ReasoningStart is also the stage of every ordinary one-message thinking request
    let lone_prefix = matches!(c.messages.as_slice(), [deepseek_recipe_core::messages::InputMessage::Assistant { prefix: true, .. }]);
    lone_prefix && cr.parsing_options.thinking_initial_stage.is_some_and(|s| s.starts_in_reasoning()) && !system_inserted
}

/// What the chat route takes from a request that recipe does not carry: vLLM's and SGLang's sampling extensions.
#[derive(Default)]
struct ChatExtras {
    top_k: u32,
    stop_ids: Vec<u32>,
    ignore_eos: bool,
    /// OpenAI's int64 seed as the sampler's 64 bits (recipe takes only [0, 2^63))
    seed: Option<u64>,
    /// the continued reasoning ends where it stands and the reply is the answer (this front end's prefix-continuation extension, for
    /// Loop Repair's clients): `</think>` closes the prompt and recipe's parser starts in the content
    close_reasoning: bool,
    single_call: bool,
}

/// The chat route's translation onto recipe's request: what OpenAI's and DeepSeek's APIs accept and
/// recipe 0.2.0 refuses or misreads is written in recipe's form, and the engine's own sampling fields are taken out. Every
/// other rule is recipe's (OpenAI's and DeepSeek's documented 400s included).
fn chat_prepass(req: &mut Value, cap: u32, default_thinking: bool) -> Result<ChatExtras, String> {
    let r = req.as_object_mut().ok_or("the request body must be a JSON object")?;
    let mut x = ChatExtras::default();
    // audio output is refused, as the official APIs refuse what a model cannot give (recipe ignores the fields)
    let audio_out = r.get("modalities").and_then(Value::as_array).is_some_and(|m| m.iter().any(|v| v.as_str() == Some("audio")))
        || r.get("audio").is_some_and(|a| !a.is_null());
    if audio_out {
        return Err("audio output is not supported: this model writes text only (modalities [\"text\"])".into());
    }
    r.remove("modalities");
    if let Some(n) = r.get("n").filter(|v| !v.is_null()) {
        if num_i64(n) != Some(1) {
            return Err("only n = 1 is supported".into());
        }
        r.remove("n");
    }
    // an integral float where recipe's typed fields take integers (4096.0), read as the integer
    for k in ["max_tokens", "max_completion_tokens", "top_logprobs"] {
        if let Some(i) = r.get(k).and_then(num_i64) {
            r.insert(k.into(), json!(i));
        }
    }
    // OpenAI's seed is an int64: a negative one is taken as its bits, as the chat route took it; the sampler's, not recipe's
    if let Some(s) = r.remove("seed").filter(|s| !s.is_null()) {
        x.seed = Some(num_i64(&s).ok_or("seed must be an integer")? as u64);
    }
    if let Some(k) = r.remove("top_k").filter(|k| !k.is_null()) {
        x.top_k = num_f64(&k).ok_or("top_k must be a number")?.max(0.0) as u32;
    }
    if let Some(Value::Array(a)) = r.remove("stop_token_ids") {
        x.stop_ids = a.iter().filter_map(|v| num_i64(v).map(|i| i as u32)).collect();
    }
    x.ignore_eos = truthy(r.remove("ignore_eos").as_ref());
    x.single_call = switch_off(Api::Chat, r);
    for k in ["parallel_tool_calls", "frequency_penalty", "presence_penalty", "repetition_penalty", "min_p"] {
        r.remove(k);
    }
    if !truthy(r.get("stream")) {
        r.remove("stream_options"); // OpenAI: only with stream; DeepSeek refuses it otherwise
    }
    // OpenAI's current name for the limit, over the deprecated max_tokens; a limit above the cap is the cap
    if let Some(m) = r.remove("max_completion_tokens").filter(|m| !m.is_null()) {
        r.insert("max_tokens".into(), m);
    }
    if r.get("max_tokens").and_then(num_f64).is_some_and(|m| m > cap as f64) {
        r.insert("max_tokens".into(), json!(cap));
    }
    // OpenAI's legacy `functions`
    let function_call = r.remove("function_call");
    let mut named_function_call = false;
    if let Some(Value::Array(f)) = r.remove("functions") {
        if !r.contains_key("tools") {
            r.insert("tools".into(), Value::Array(f.into_iter().map(|f| json!({"type": "function", "function": f})).collect()));
            // its legacy chooser as tool_choice: "none", "auto", or {"name": ...} for that function
            match function_call {
                Some(Value::String(s)) if !r.contains_key("tool_choice") => {
                    r.insert("tool_choice".into(), json!(s));
                }
                Some(Value::Object(o)) if !r.contains_key("tool_choice") => {
                    named_function_call = true;
                    r.insert("tool_choice".into(), json!({"type": "function", "function": {"name": o.get("name").cloned().unwrap_or(Value::Null)}}));
                }
                _ => {}
            }
        }
    }
    if let Some(Value::Array(tools)) = r.get_mut("tools") {
        for t in tools.iter_mut().filter_map(Value::as_object_mut) {
            t.entry("type").or_insert(json!("function"));
            if let Some(f) = t.get_mut("function").and_then(Value::as_object_mut) {
                f.remove("strict"); // recipe has no strict mode; OpenAI SDKs set it
            }
        }
    }
    // Thinking and effort by the chat route's rule, written in recipe's fields: every switch clients send
    // (DeepSeek's `thinking`, a plain boolean, chat_template_kwargs.thinking / .enable_thinking, OpenRouter's reasoning.enabled),
    // every effort field (top-level, chat_template_kwargs, reasoning.effort); any off-switch or effort `none` wins. A request
    // that names none of them is left alone: recipe applies the served default.
    let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
    let reasoning = r.get("reasoning").and_then(Value::as_object);
    let given = |v: Option<&Value>| v.filter(|v| !v.is_null()).cloned();
    let top_effort = given(r.get("reasoning_effort"));
    let template_effort = given(ctk.and_then(|c| c.get("reasoning_effort")));
    let nested_effort = given(reasoning.and_then(|c| c.get("effort")));
    let nested_reasoning_effort = given(reasoning.and_then(|c| c.get("reasoning_effort")));
    let mut effort_off = false;
    for e in [&top_effort, &template_effort, &nested_effort, &nested_reasoning_effort].into_iter().flatten() {
        effort_off |= effort_budget(Some(e), 75)? == 0;
    }
    let switch = |v: Option<&Value>| v.filter(|v| !v.is_null()).map(|v| truthy(Some(v)));
    let switches = [
        r.get("thinking").filter(|v| !v.is_null()).map(thinking_switch).transpose()?.flatten(),
        switch(ctk.and_then(|c| c.get("thinking"))),
        switch(ctk.and_then(|c| c.get("enable_thinking"))),
        switch(reasoning.and_then(|c| c.get("enabled"))),
    ];
    let nested = given(reasoning.and_then(|c| c.get("effort").or_else(|| c.get("reasoning_effort"))));
    let effort = template_effort.as_ref().or(top_effort.as_ref()).or(nested.as_ref()).map(|e| effort_budget(Some(e), 75)).transpose()?;
    let off = effort_off || switches.contains(&Some(false));
    let on = switches.contains(&Some(true)) || top_effort.is_some() || nested_effort.is_some();
    for k in ["thinking", "chat_template_kwargs", "reasoning", "reasoning_effort"] {
        r.remove(k);
    }
    // thinking = no off-switch and (an on-switch or the served default); an effort inside chat_template_kwargs only says how much
    let thinking = !off && (on || default_thinking);
    // DeepSeek refuses a forced choice in thinking mode; said in the legacy field's own name when the request used it
    if named_function_call && thinking {
        return Err("a named function_call is not supported in thinking mode; send thinking {\"type\": \"disabled\"} with it".into());
    }
    if off || on || effort.is_some() {
        r.insert("thinking".into(), json!({"type": if thinking { "enabled" } else { "disabled" }}));
        // a budget of 1-100 as recipe's nearest name (it renders 50, 75 and 100)
        if let Some(b) = effort.filter(|_| thinking) {
            r.insert("reasoning_effort".into(), json!(match b { b if b >= 88 => "max", b if b >= 63 => "high", _ => "low" }));
        }
    }
    // OpenAI's allowed_tools: the listed tools, chosen as its mode says
    if let Some(at) = r.get("tool_choice").filter(|c| c.get("type").and_then(Value::as_str) == Some("allowed_tools")).map(|c| c["allowed_tools"].clone()) {
        let names: Vec<String> = at["tools"].as_array().into_iter().flatten()
            .filter_map(|t| t.get("function").and_then(|f| f.get("name")).or_else(|| t.get("name")).and_then(Value::as_str).map(str::to_string))
            .collect();
        if let Some(Value::Array(tools)) = r.get_mut("tools") {
            tools.retain(|t| t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).is_some_and(|n| names.iter().any(|x| x == n)));
        }
        r.insert("tool_choice".into(), json!(at["mode"].as_str().unwrap_or("auto")));
    }
    // a json_object without "json" in its messages from the claude-mem client (`user`) is taken out, not refused
    let observer = r.get("user").and_then(Value::as_str) == Some("claude-mem"); // the client names itself in `user`
    if observer && r.get("response_format").and_then(|f| f.get("type")).and_then(Value::as_str) == Some("json_object") && !mentions_json(r.get("messages")) {
        eprintln!("chat: the claude-mem observer's json_object without \"json\" in its messages: response_format taken out");
        r.remove("response_format");
    }
    let Some(Value::Array(msgs)) = r.get_mut("messages") else { return Ok(x) };
    let last = msgs.len().saturating_sub(1);
    for (i, m) in msgs.iter_mut().enumerate() {
        let Some(m) = m.as_object_mut() else { continue };
        if m.get("role").and_then(Value::as_str) == Some("developer") {
            m.insert("role".into(), json!("system")); // OpenAI's role for new models
        }
        let assistant = m.get("role").and_then(Value::as_str) == Some("assistant");
        if i != last {
            m.remove("prefix"); // DeepSeek's prefix continuation is the last message's
        }
        if let Some(c) = m.remove("close_reasoning") {
            x.close_reasoning = i == last && assistant && truthy(Some(&c)) && truthy(m.get("prefix"));
        }
        if assistant {
            if let Some(reasoning) = m.remove("reasoning").filter(Value::is_string) {
                // an empty reasoning_content beside it is as absent: a client that fills both names keeps its reasoning
                if m.get("reasoning_content").is_none_or(|v| v.is_null() || v.as_str() == Some("")) {
                    m.insert("reasoning_content".into(), reasoning); // vLLM >= 0.20 / OpenRouter name
                }
            }
            if m.get("tool_calls").and_then(Value::as_array).is_some_and(|a| a.is_empty()) {
                m.remove("tool_calls");
            }
            if let Some(Value::Array(calls)) = m.get_mut("tool_calls") {
                for c in calls.iter_mut().filter_map(Value::as_object_mut) {
                    c.entry("type").or_insert(json!("function"));
                    if let Some(f) = c.get_mut("function").and_then(Value::as_object_mut) {
                        if let Some(a) = f.get("arguments").filter(|a| !a.is_string()).cloned() {
                            f.insert("arguments".into(), json!(a.to_string()));
                        }
                    }
                }
            }
            if let Some(Value::Array(parts)) = m.get_mut("content") {
                parts.retain(|p| p.get("type").and_then(Value::as_str) != Some("refusal"));
            }
            if m.get("content").is_none_or(Value::is_null) && !m.contains_key("tool_calls") {
                m.insert("content".into(), json!(""));
            }
        } else if m.get("content").is_none_or(Value::is_null) {
            m.insert("content".into(), json!(""));
        }
        if let Some(Value::Array(parts)) = m.get_mut("content") {
            parts.iter_mut().for_each(image_part);
        }
    }
    Ok(x)
}

/// An image part in OpenAI's form: `image_url` given as a bare string, an Anthropic-shaped `image`, an unknown `detail`; a file
/// part in OpenAI's form.
fn image_part(p: &mut Value) {
    let Some(o) = p.as_object_mut() else { return };
    match o.get("type").and_then(Value::as_str) {
        // OpenAI's file part nests its fields under `file` (FileContentPart, developers.openai.com/api/reference/resources/chat);
        // recipe 0.2.0 reads them flat on the part
        Some("file") => {
            if let Some(Value::Object(f)) = o.remove("file") {
                for (k, v) in f {
                    o.entry(k).or_insert(v);
                }
            }
        }
        Some("image") => {
            let url = match o.get("source") {
                Some(s) if s.get("type").and_then(Value::as_str) == Some("base64") => {
                    format!("data:{};base64,{}", s["media_type"].as_str().unwrap_or("image/png"), s["data"].as_str().unwrap_or(""))
                }
                Some(s) => s.get("url").and_then(Value::as_str).unwrap_or("").to_string(),
                None => o.get("url").and_then(Value::as_str).unwrap_or("").to_string(),
            };
            *p = json!({"type": "image_url", "image_url": {"url": url}});
        }
        Some("image_url") => {
            if let Some(u) = o.get("image_url").and_then(Value::as_str).map(str::to_string) {
                o.insert("image_url".into(), json!({"url": u}));
            }
            if let Some(iu) = o.get_mut("image_url").and_then(Value::as_object_mut) {
                if !iu.get("detail").and_then(Value::as_str).is_some_and(|d| ["auto", "low", "high", "original"].contains(&d)) {
                    iu.remove("detail");
                }
            }
        }
        _ => {}
    }
}

/// Whether any message's text names JSON (OpenAI's rule for `json_object`).
fn mentions_json(msgs: Option<&Value>) -> bool {
    let text = |c: &Value| -> String {
        match c {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect::<Vec<_>>().join(" "),
            _ => String::new(),
        }
    };
    msgs.and_then(Value::as_array).is_some_and(|m| m.iter().any(|m| text(&m["content"]).to_ascii_lowercase().contains("json")))
}

/// The image payloads still held in the request's conversation (its sources' data URLs and bytes).
#[cfg(test)]
pub(crate) fn image_payload_bytes(cr: &ConversationRequest) -> usize {
    use deepseek_recipe_core::messages::InputMessage;
    let one = |s: &ImageSource| match s {
        ImageSource::DataUrl { data_url, .. } => data_url.len(),
        ImageSource::Url { url, .. } => url.len(),
        ImageSource::Bytes { data, .. } => data.len(),
    };
    cr.conversation
        .messages
        .iter()
        .map(|m| match m {
            InputMessage::System { image_sources, .. } | InputMessage::User { image_sources, .. } | InputMessage::Tool { image_sources, .. } => image_sources.iter().map(one).sum(),
            _ => 0,
        })
        .sum()
}

/// The request's conversation without its images' payloads, once `render` has taken them: the conversation is kept
/// for the request's life (its parsing options and thinking mode), and its image sources were a second copy of every inline image
/// beside the records the workers read, uncounted. Nothing renders the conversation again (recipe's reply side reads only its
/// thinking mode).
pub(crate) fn forget_image_payloads(cr: &mut ConversationRequest) {
    use deepseek_recipe_core::messages::InputMessage;
    for m in &mut cr.conversation.messages {
        if let InputMessage::System { image_sources, .. } | InputMessage::User { image_sources, .. } | InputMessage::Tool { image_sources, .. } = m {
            *image_sources = Vec::new();
        }
    }
}

/// Tool-call arguments and tool schemas with numbers written as Python writes them (`json.dumps`):
/// `0.00001` is `1e-05`, `1E5` is `100000.0`, `-0` is `0`. Non-object arguments stay.
pub(crate) fn numbers_as_python_writes_them(cr: &mut ConversationRequest) {
    use deepseek_recipe_core::messages::InputMessage;
    use deepseek_recipe_core::tools::ToolDefinition;
    let tools = |tools: &mut [ToolDefinition]| {
        for t in tools {
            if let Ok(v) = serde_json::from_str(&crate::pyjson::dumps(&t.parameters)) {
                t.parameters = v;
            }
        }
    };
    for m in &mut cr.conversation.messages {
        match m {
            InputMessage::Assistant { tool_calls: Some(calls), .. } => {
                for c in calls {
                    let mut v = crate::pyjson::loads(&c.arguments);
                    if let Some(Value::String(inner)) = &v {
                        v = crate::pyjson::loads(inner);
                    }
                    if let Some(v @ Value::Object(_)) = v {
                        c.arguments = crate::pyjson::dumps(&v);
                    }
                }
            }
            InputMessage::System { tools: Some(t), .. } => tools(t),
            _ => {}
        }
    }
    tools(&mut cr.conversation.tools);
}

/// The prompt as recipe renders it, with its special ranges, and the media worker's image records in prompt order. A range whose
/// spelling is no added token of `tok` is refused here (500): past this, encoding the prompt cannot fail.
fn render(cr: &ConversationRequest, tok: &crate::tokenizer::Tokenizer) -> Result<(Rendered, Vec<Value>), ApiError> {
    let bad = |m: String| ApiError(StatusCode::BAD_REQUEST, "invalid_request_error".into(), m);
    let rendered = DeepseekV41Encoding::new().render_conversation(&cr.conversation);
    let prompt = Rendered { text: rendered.prompt, ranges: rendered.special_ranges };
    tok.check_ranges(&prompt.text, &prompt.ranges).map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "server_error".into(), e))?;
    // `detail: low` goes with its image (DeepSeek: downscaled to 512 x 512 before inference; the worker does it, and puts the detail in
    // the image's hash); high, original and auto are the original, and their records stay as they were
    let record = |url: &str, low: bool| {
        let mut r = json!({"type": "image", "url": url});
        if low {
            r["detail"] = json!("low");
        }
        r
    };
    let images = rendered
        .image_sources
        .iter()
        .map(|s| match s {
            ImageSource::DataUrl { data_url, .. } => Ok(record(data_url, s.detail().is_low())),
            ImageSource::Url { url, .. } => Ok(record(url, s.detail().is_low())),
            ImageSource::Bytes { path, .. } => Err(bad(format!("{path}: an image given as bytes is not taken here; send a data URL or an http(s) URL"))),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if images.len() > crate::vision::MAX_IMAGES {
        return Err(bad(format!("at most {} images per request", crate::vision::MAX_IMAGES)));
    }
    Ok((prompt, images))
}

/// The generation routes' key check, before the body is read (axum reads a `Bytes` body whole before the handler runs): an answer
/// in the route's protocol (Anthropic's error on /v1/messages, OpenAI's on the others, /v1/responses with its string code).
pub(super) async fn key_first(State(app): State<Arc<App>>, req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    if check_auth(&app, req.headers()).is_err() {
        let path = req.uri().path();
        let api = if path.starts_with("/v1/messages") {
            Api::Messages
        } else if path.starts_with("/v1/responses") {
            Api::Responses
        } else {
            Api::Chat
        };
        return api_error(api, StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key");
    }
    next.run(req).await
}

/// A body over this is worked on off the async runtime (`off_runtime`).
const BIG_BODY: usize = 1 << 20;

/// `f` on the blocking pool when `big` (CPU work of tens of ms or more that would hold a runtime thread other requests' streams need),
/// else here.
async fn off_runtime<R: Send + 'static>(big: bool, f: impl FnOnce() -> R + Send + 'static) -> R {
    if big {
        tokio::task::spawn_blocking(f).await.expect("a request body's work panicked")
    } else {
        f()
    }
}

async fn serve<T>(app: Arc<App>, headers: HeaderMap, body: Bytes, api: Api, lease: Option<Arc<crate::lease::Lease>>) -> Response
where
    T: ProtocolRequest + DeserializeOwned + 'static,
    ChunkOf<T>: Serialize + Send,
{
    if check_auth(&app, &headers).is_err() {
        return api_error(api, StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key");
    }
    // A big body's work (its JSON, the pass, recipe's conversion and rendering, the inline images' checks: tens to hundreds of ms on
    // tens of MB) runs on the blocking pool, never on a runtime thread another user's stream needs.
    let big = body.len() > BIG_BODY;
    // the chat route: videos to frames, then the translation onto recipe's request
    let (body, extras, received) = if api == Api::Chat {
        let parsed = {
            let body = body.clone();
            off_runtime(big, move || serde_json::from_slice::<Value>(&body)).await
        };
        let mut req: Value = match parsed {
            Ok(v) => v,
            Err(e) => return api_error(api, StatusCode::BAD_REQUEST, "invalid_request_error", format!("invalid JSON: {e}")),
        };
        drop(body);
        // a clip's frames are images: the request's images and frames together are at most its path's own limit (image_limit); its
        // clips go to the media workers like any image call
        if let Err(e) = crate::video::expand(&mut req, app.cfg.image_addr(), crate::server::image_limit(&app), Some(&app.workers), lease.as_ref()).await {
            return if crate::vision::is_too_large(&e) {
                api_error(api, StatusCode::PAYLOAD_TOO_LARGE, "invalid_request_error", e)
            } else if e.starts_with("cannot read") || crate::vision::is_request_error(&e) {
                api_error(api, StatusCode::BAD_REQUEST, "invalid_request_error", e)
            } else {
                api_error(api, StatusCode::SERVICE_UNAVAILABLE, "server_error", e)
            };
        }
        // the dump keeps the body as the client sent it (videos as their frames), not the pass's translation
        let received = if app.cfg.dump_dir.is_some() { Some(req.clone()) } else { None };
        let (cap, thinking) = (app.cfg.max_tokens_cap, app.cfg.default_thinking);
        let passed = off_runtime(big, move || chat_prepass(&mut req, cap, thinking).map(|x| (Bytes::from(serde_json::to_vec(&req).unwrap_or_default()), x))).await;
        match passed {
            Ok((b, x)) => (b, x, received),
            Err(e) => return api_error(api, StatusCode::BAD_REQUEST, "invalid_request_error", e),
        }
    } else {
        (body, ChatExtras::default(), None)
    };
    let worked = {
        let app = app.clone();
        off_runtime(big, move || -> Result<(ConversationRequest, Asked, Rendered, Vec<Value>), ApiError> {
            let (mut cr, asked) = convert::<T>(&app.cfg, &body, &app.repair, api)?;
            drop(body);
            let (prompt, images) = render(&cr, &app.tok)?;
            forget_image_payloads(&mut cr); // the records are the one copy of the images kept for the request's life
            // what the request itself shows of its images is checked before its stream opens, so a refusal is the protocol's 400 and
            // not an error event in a 200: their number on the way it will go (image_limit), and DeepSeek's limits on its inline
            // images (32 MiB an image, 64 MiB a request, the sides from each header). URL images are checked by their PLAN.
            if !images.is_empty() && app.cfg.image_addr().is_some() {
                let shown = match crate::server::too_many_images(&app, images.len()) {
                    Some(e) => Err(e),
                    None => crate::vision::check_inline(&images),
                };
                shown.map_err(|e| ApiError(StatusCode::BAD_REQUEST, "invalid_request_error".into(), e))?;
            }
            Ok((cr, asked, prompt, images))
        })
        .await
    };
    let (mut cr, mut asked, mut prompt, images) = match worked {
        Ok(w) => w,
        Err(e) => return api_error(api, e.0, &e.1, e.2),
    };
    asked.single_call |= extras.single_call;
    if let Some(r) = received {
        asked.dump = r;
    }
    if extras.close_reasoning {
        if !matches!(cr.parsing_options.thinking_initial_stage, Some(ThinkingInitialStage::ReasoningContinuation | ThinkingInitialStage::ReasoningStart)) {
            return api_error(api, StatusCode::BAD_REQUEST, "invalid_request_error", "close_reasoning closes a continued reasoning: thinking on, the last message an assistant prefix with reasoning_content and no content");
        }
        prompt.push_special(crate::encoding::THINK_END);
        cr.parsing_options.thinking_initial_stage = Some(ThinkingInitialStage::ContentContinuation);
    }
    // an image with no media worker to read it is refused here, before the gate, as the chat route refused it
    if !images.is_empty() && app.cfg.image_addr().is_none() {
        return api_error(api, StatusCode::BAD_REQUEST, "invalid_request_error", "image, audio and video input are not supported");
    }
    let io = &cr.inference_options;
    let has_images = !images.is_empty();
    let mut p = Prepared {
        prompt,
        mode: if cr.parsing_options.thinking_initial_stage.is_some() { ThinkingMode::Thinking } else { ThinkingMode::Chat },
        // the chat route's parser runs beside recipe's for Loop Repair (where the reasoning ends); the finish comes from the
        // engine and the reply's ids (`Gen::calls_open`), recipe telling a call from a stop
        tools: cr.parsing_options.parse_tool_calls,
        stream: cr.stream,
        include_usage: true,
        max_tokens: io.max_tokens.unwrap_or(app.cfg.max_tokens_cap).clamp(1, app.cfg.max_tokens_cap),
        temperature: asked.temperature,
        top_p: asked.top_p,
        top_k: extras.top_k,
        logprobs: asked.logprobs,
        seed: extras.seed.or(io.seed),
        stops: cr.parsing_options.stop_sequences.clone(),
        stop_ids: extras.stop_ids,
        ignore_eos: extras.ignore_eos,
        images: Arc::new(images),
        image_held: None,
        // a request with nothing to read lets its lease go at once (a body whose scan matched text that names an image part)
        lease: lease.filter(|_| has_images),
        model: asked.model.clone(),
        key_label: asked.key_label.clone(),
        ablit: asked.ablit,
        raw: true,
        // where recipe's parser starts: a continued answer (DeepSeek's prefix with content) is the answer from its first id
        reasoning_first: cr.parsing_options.thinking_initial_stage.is_some_and(|s| s.starts_in_reasoning()),
    };
    // the request's share of the image memory (it waits for room in the images' own budget at its start; never refused)
    hold_images(&app.image_mem, &mut p);
    if p.stream && !app.gate.open(app.engine.info().is_some()) {
        return stream::<T>(app, api, p, cr, asked.dump, asked.single_call, Begin::Wait);
    }
    let pass = match app.gate.enter(&app.engine).await {
        Ok(pass) => pass,
        Err(r) => {
            let e = refused(r);
            let mut resp = api_error(api, e.0, &e.1, e.2);
            resp.headers_mut().insert("retry-after", RETRY_AFTER_S.into());
            return resp;
        }
    };
    if p.stream {
        // a text request starts before its stream opens, so an error known before the first byte (the prompt past the window, the
        // engine gone, the engine's refusal within FIRST_EVENT_WAIT) is the protocol's HTTP error, which clients act on by status; a
        // stream with an error event in a 200 is not. An image request opens its stream first: its images' encoding can take long, and
        // the stream's keep-alive covers that.
        if p.images.is_empty() {
            let mut gen = match start(&app, &p, pass).await {
                Ok(g) => g,
                Err(e) => return api_error(api, e.0, &e.1, e.2),
            };
            if let Some(e) = gen.refused_at_start(FIRST_EVENT_WAIT).await {
                dump(&app, &asked.dump, &p, &gen);
                return gen_error(api, e);
            }
            return stream::<T>(app, api, p, cr, asked.dump, asked.single_call, Begin::Started(gen));
        }
        return stream::<T>(app, api, p, cr, asked.dump, asked.single_call, Begin::Pass(pass));
    }
    // not streamed: the whole reply's chunks, then recipe's processor over them into the protocol's response
    let mut gen = match start(&app, &p, pass).await {
        Ok(g) => g,
        Err(e) => return api_error(api, e.0, &e.1, e.2),
    };
    dump(&app, &asked.dump, &p, &gen);
    records_to_source(&mut p);
    gen.hold_done_end(); // the engine's end is recorded once recipe has read the reply (finish_end below)
    let mut chunks = vec![ready(&gen)];
    let mut out = Vec::new();
    let (finish, usage) = loop {
        let end = gen.next(&mut out).await;
        out.clear();
        text_chunk(&mut gen, &mut chunks);
        match end {
            None => continue,
            Some(Ok(x)) => break x,
            Some(Err(e)) => {
                gen.finish_end();
                return gen_error(api, e);
            }
        }
    };
    chunks.push(last_chunk(finish));
    let id = response_id(&app, api);
    let mut response = T::Response::new(id.clone(), p.model.clone(), now_secs(), usage.prompt, usage.cached as usize);
    let calls = Arc::new(std::sync::Mutex::new(Calls { single: asked.single_call, ..Calls::default() }));
    let generator = Watch::new(T::chunk_generator(&cr, id, p.model.clone()), &calls);
    let processor = StreamProcessor::new(generator, without_stops(&cr)).with_tokenizer(RecipeTokens(app.tok.clone()));
    let mut events = std::pin::pin!(processor.into_protocol_stream(tokio_stream::iter(chunks)));
    while let Some(c) = events.next().await {
        match c {
            Ok(c) => response.accumulate(c),
            Err(e) => {
                gen.front_ends("recipe could not read the reply; the front answered the protocol's error");
                gen.finish_end();
                return api_error(api, StatusCode::INTERNAL_SERVER_ERROR, "server_error", format!("the reply could not be read: {e:?}"));
            }
        }
    }
    // a call whose arguments could not be read is no call a client may run (Anthropic's SDK throws on one; on /v1/responses the
    // input would be the parser's marker); the last call, when the engine's limit cut it inside, stays as cut
    if api != Api::Chat && calls.lock().unwrap().unreadable(gen.cut_by_limit) {
        gen.front_ends("a tool call in the reply could not be read; the front answered the protocol's error");
        gen.finish_end();
        return api_error(api, StatusCode::INTERNAL_SERVER_ERROR, "server_error", UNREADABLE);
    }
    let mut body = match serde_json::to_value(&response) {
        Ok(v) => v,
        Err(e) => {
            gen.front_ends("the response could not be written; the front answered the protocol's error");
            gen.finish_end();
            return api_error(api, StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string());
        }
    };
    gen.finish_end();
    if let Some(u) = body.get_mut("usage") {
        engine_usage(api, u, &usage);
    }
    echo_switch(api, asked.single_call, &mut body);
    report_stop(api, &mut body, gen.stop_seq.as_deref());
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

/// The error of a reply with a tool call whose arguments could not be read (`Calls`).
const UNREADABLE: &str = "the model wrote a tool call whose arguments could not be read";

/// What recipe's parser made of the reply's tool calls, call by call (`Watch` sees every parsed chunk before recipe's protocol layer
/// does): each call's arguments as the parser wrote them, and whether it read the call's end (`OutputChunk::ToolCallArgumentsEnd`:
/// the closing tag, or a tag it cannot read, which ends the call as arguments no JSON reader takes).
///
/// A call whose arguments do not parse is no call a client may run: /v1/messages and /v1/responses answer the error. A call the
/// engine's limit cut is a cut call, answered as cut (max_tokens / incomplete). Only a call the parser never ended can be one: the
/// last call, still open when the output ended (a call the parser ended is unreadable whatever cut the reply after it).
#[derive(Default)]
struct Calls {
    /// each call named so far: its arguments, and whether the parser read its end
    calls: Vec<(String, bool)>,
    /// the reply's finish reached the protocol layer
    finished: bool,
    single: bool,
}

impl Calls {
    fn see(&mut self, chunk: &OutputChunk) {
        match chunk {
            OutputChunk::ToolCallNamed { .. } => self.calls.push((String::new(), false)),
            OutputChunk::ToolCallArgumentsDelta { arguments } => {
                if let Some(c) = self.calls.last_mut() {
                    c.0.push_str(arguments);
                }
            }
            OutputChunk::ToolCallArgumentsEnd { arguments } => {
                if let Some(c) = self.calls.last_mut() {
                    c.0.push_str(arguments);
                    c.1 = true;
                }
            }
            OutputChunk::Finish { .. } => self.finished = true,
            _ => {}
        }
    }

    /// A call the parser ended whose arguments do not parse: known at its end, so a stream stops there.
    fn ended_unreadable(&self) -> bool {
        self.calls.iter().any(|(a, ended)| *ended && serde_json::from_str::<serde::de::IgnoredAny>(a).is_err())
    }

    /// The reply finished with its last call open, and not because the engine's limit cut it (`cut`): an end of sequence, a stop or
    /// the loop guard inside a call.
    fn open_at_the_end(&self, cut: bool) -> bool {
        self.finished && !cut && self.calls.last().is_some_and(|(a, ended)| !*ended && serde_json::from_str::<serde::de::IgnoredAny>(a).is_err())
    }

    /// The finished reply has a call no client may run.
    fn unreadable(&self, cut: bool) -> bool {
        self.ended_unreadable() || self.open_at_the_end(cut)
    }
}

/// recipe's chunk generator for a protocol, with `Calls` kept from the parsed chunks it is given, and each token's
/// log-probabilities let through once: recipe gives every piece of one decoded text the whole text's (`OutputChunk`: "Content split
/// from one decoded text carries the log probabilities of the whole text"), which would list those tokens once a piece.
struct Watch<G> {
    inner: G,
    calls: Arc<std::sync::Mutex<Calls>>,
    /// the log-probabilities let through last
    given: Option<Arc<[TokenLogprob]>>,
    /// the client turned parallel calls off: the reply keeps its first call; `first_ended`: that call ended
    single: bool,
    first_ended: bool,
}

impl<G> Watch<G> {
    fn new(inner: G, calls: &Arc<std::sync::Mutex<Calls>>) -> Self {
        let single = calls.lock().unwrap().single;
        Watch { inner, calls: calls.clone(), given: None, single, first_ended: false }
    }
}

impl<G: ChunkGenerator> ChunkGenerator for Watch<G> {
    type Chunk = G::Chunk;

    async fn generate(&mut self, mut chunk: OutputChunk) -> Vec<Self::Chunk> {
        if self.single {
            match &mut chunk {
                // the switch is off: a call after the first never reaches the client; usage still counts it
                OutputChunk::ToolCallBegin | OutputChunk::ToolCallNamed { .. } | OutputChunk::ToolCallArgumentsDelta { .. } | OutputChunk::ToolCallArgumentsEnd { .. }
                    if self.first_ended =>
                {
                    return Vec::new();
                }
                OutputChunk::ToolCallArgumentsEnd { .. } => self.first_ended = true,
                // the limit cut the reply after the first call ended: the client sees one whole call
                OutputChunk::Finish { finish_reason, .. } if self.first_ended && *finish_reason == FinishReason::Length => *finish_reason = FinishReason::ToolCalls,
                _ => {}
            }
        }
        self.calls.lock().unwrap().see(&chunk);
        if let OutputChunk::Content { logprobs, .. } | OutputChunk::Reasoning { logprobs, .. } = &mut chunk {
            let again = matches!((&*logprobs, &self.given), (Some(now), Some(given)) if Arc::ptr_eq(now, given));
            if again {
                *logprobs = None;
            } else if logprobs.is_some() {
                self.given = logprobs.clone();
            }
        }
        self.inner.generate(chunk).await
    }
}

/// The tokenizer recipe decodes the reply's ids with: every added token is a token of its own (`is_special_token`), so the
/// parser matches `</think>` and the DSML markers only as the model's tokens; the same characters in plain tokens are text
/// (deepseek-recipe #67's answer: read as text, a spelled DSML opener would start a tool-call block and lose the rest of the reply).
struct RecipeTokens(Arc<crate::tokenizer::Tokenizer>);

impl deepseek_recipe::stream::StreamTokenizer for RecipeTokens {
    fn decode_ids(&self, ids: &[u32], _skip_special_tokens: bool) -> Result<String, String> {
        Ok(self.0.decode(ids))
    }

    fn count_tokens(&self, text: &str) -> Option<usize> {
        Some(self.0.encode(text).len())
    }

    /// The vocabulary's spelling of an id, for its log-probabilities: a plain token's bytes in GPT-2's byte-level characters, which
    /// recipe reads back into the token's text and bytes; an added token as it is written.
    fn id_to_token(&self, id: u32) -> Option<String> {
        static CHARS: std::sync::OnceLock<[char; 256]> = std::sync::OnceLock::new();
        let bytes = self.0.token_bytes(id);
        if bytes.is_empty() {
            return None;
        }
        if self.0.is_added(id) {
            return Some(String::from_utf8_lossy(bytes).into_owned());
        }
        let chars = CHARS.get_or_init(crate::tokenizer::bytes_to_unicode);
        Some(bytes.iter().map(|&b| chars[b as usize]).collect())
    }

    fn is_special_token(&self, id: u32) -> bool {
        self.0.is_added(id)
    }

    /// From the bytes: a lead byte at most three bytes back whose character is longer than what follows it.
    fn ends_inside_a_character(&self, ids: &[u32]) -> Option<bool> {
        Some(ends_inside_a_character(&self.0.decode_bytes(ids)))
    }
}

/// The engine's prompt usage written over recipe's in a protocol's usage object (`u`). recipe reports the prompt usage of its
/// first `Ready` only, the plan made before the engine said what it reused (a fork, a lost prefix, an image: the engine's
/// cached count differs), so the counts the client and the gateway bill by are put right here: Anthropic's `input_tokens`
/// (the prompt less what was read from cache) and `cache_read_input_tokens`; Responses' `input_tokens`, its cached tokens,
/// the reasoning tokens and the total; chat's prompt tokens, cached tokens (OpenAI's and DeepSeek's names) and total. On every
/// route the output count is the engine's too.
fn engine_usage(api: Api, u: &mut Value, usage: &Usage) {
    let Some(u) = u.as_object_mut() else { return };
    // the engine's counts: every id it generated and the front end kept (an EOS too), nothing the front end wrote in itself
    // (Loop Repair's `</think>`); recipe's count of the ids it decoded differs by those
    let (prompt, cached, completion) = (usage.prompt as u64, usage.cached as u64, usage.completion as u64);
    match api {
        Api::Messages => {
            u.insert("input_tokens".into(), json!(prompt.saturating_sub(cached)));
            u.insert("cache_read_input_tokens".into(), json!(cached));
            u.insert("output_tokens".into(), json!(completion));
        }
        Api::Responses => {
            u.insert("input_tokens".into(), json!(prompt));
            u.insert("input_tokens_details".into(), json!({"cached_tokens": cached}));
            if let Some(d) = u.get_mut("output_tokens_details").and_then(Value::as_object_mut) {
                d.insert("reasoning_tokens".into(), json!(usage.reasoning));
            }
            u.insert("output_tokens".into(), json!(completion));
            u.insert("total_tokens".into(), json!(prompt + completion));
        }
        Api::Chat => {
            u.insert("prompt_tokens".into(), json!(prompt));
            u.insert("prompt_tokens_details".into(), json!({"cached_tokens": cached}));
            // DeepSeek's names for the same split (its API reports both)
            u.insert("prompt_cache_hit_tokens".into(), json!(cached));
            u.insert("prompt_cache_miss_tokens".into(), json!(prompt.saturating_sub(cached)));
            if let Some(d) = u.get_mut("completion_tokens_details").and_then(Value::as_object_mut) {
                d.insert("reasoning_tokens".into(), json!(usage.reasoning));
            }
            u.insert("completion_tokens".into(), json!(completion));
            u.insert("total_tokens".into(), json!(prompt + completion));
        }
    }
}

/// The usage object of a stream's event that carries the reply's final usage: Anthropic's `message_delta`, Responses'
/// `response.completed` / `response.incomplete`, a chat chunk with usage (asked for with `stream_options.include_usage`;
/// recipe puts it on the last chunk, as DeepSeek's API does). The earlier events carry the plan or none.
fn final_usage(api: Api, ev: &mut Value) -> Option<&mut Value> {
    let kind = ev.get("type").and_then(Value::as_str).unwrap_or("").to_string();
    match (api, kind.as_str()) {
        (Api::Messages, "message_delta") => ev.get_mut("usage"),
        (Api::Responses, "response.completed" | "response.incomplete") => ev.get_mut("response").and_then(|r| r.get_mut("usage")),
        (Api::Chat, _) => ev.get_mut("usage").filter(|u| u.is_object()),
        _ => None,
    }
}

/// Whether a stream's event says the reply finished: the final-usage event of Anthropic and Responses; on chat a chunk with a
/// finish_reason (it carries usage only when the client asked for it).
fn ends_reply(api: Api, ev: &mut Value) -> bool {
    match api {
        Api::Chat => ev.get("choices").and_then(Value::as_array).is_some_and(|c| c.iter().any(|c| !c["finish_reason"].is_null())),
        _ => final_usage(api, ev).is_some(),
    }
}

/// The Responses object echoes `parallel_tool_calls`: with the switch off every event says `false`.
fn echo_switch(api: Api, single: bool, v: &mut Value) {
    if api == Api::Responses && single {
        let whole = v.get("object").and_then(Value::as_str) == Some("response");
        let target = if whole { Some(&mut *v) } else { v.get_mut("response") };
        if let Some(Value::Object(r)) = target {
            r.insert("parallel_tool_calls".into(), Value::Bool(false));
        }
    }
}

/// The prompt's usage as planned when the request starts: its size and the prefix the engine is asked to reuse. recipe
/// reports these (its first `Ready`) and no later ones; the engine's own numbers are written over them as the reply goes out
/// (`engine_usage`).
fn ready(gen: &Gen) -> InferenceChunk {
    InferenceChunk::Ready {
        system_fingerprint: None,
        prompt_usage: PromptUsage { prompt_tokens: gen.n_prompt, prompt_cache_hit_tokens: gen.n_prompt.saturating_sub(gen.suffix.len()) },
    }
}

/// The reply since the last call: its ids (recipe decodes them with `RecipeTokens`, so a control token and its spelling in plain
/// tokens stay apart; recipe counts them), with their log-probabilities when the request asked for them, and after a stop string
/// the text that passed of the id it ended inside, with the count of the ids it ended.
fn text_chunk(gen: &mut Gen, chunks: &mut Vec<InferenceChunk>) {
    let Some(runs) = gen.take_raw_ids() else { return };
    chunks.extend(runs.into_iter().map(|(token_ids, logprobs)| InferenceChunk::Tokens { token_ids, logprobs }));
    if let Some((content, token_count)) = gen.take_raw_tail() {
        chunks.push(InferenceChunk::Text { content, token_count });
    }
}

/// recipe's parsing options without the request's stop strings: the front end matches them (it stops the engine) and reports
/// the one that came (`report_stop`); recipe matching them again lost a match where its parser restarts one (a leading newline
/// it strips, the reasoning's end) and wrote the stop out as answer text.
fn without_stops(cr: &ConversationRequest) -> deepseek_recipe::stream::ParsingOptions {
    let mut o = cr.parsing_options.clone();
    o.stop_sequences.clear();
    o
}

/// A stop string the front end matched in the answer ends the reply as Anthropic says it: stop_reason stop_sequence and the stop,
/// where recipe says end_turn (a tool call or the length limit stays as recipe says). On the whole message and on the stream's
/// message_delta; the Responses API has no stop strings.
fn report_stop(api: Api, v: &mut Value, stop: Option<&str>) {
    let (Api::Messages, Some(stop)) = (api, stop) else { return };
    let kind = v.get("type").and_then(Value::as_str).unwrap_or("").to_string();
    let target = match kind.as_str() {
        "message" => Some(v),
        "message_delta" => v.get_mut("delta"),
        _ => None,
    };
    if let Some(t) = target.filter(|t| t.get("stop_reason").and_then(Value::as_str) == Some("end_turn")) {
        t["stop_reason"] = json!("stop_sequence");
        t["stop_sequence"] = json!(stop);
    }
}

/// How a reply finished (the engine's prompt usage goes in at `engine_usage`: a `Ready` here would change nothing recipe reports).
fn last_chunk(finish: Finish) -> InferenceChunk {
    // recipe tells a tool call or a stop sequence from a plain stop itself
    let finish_reason = if finish == Finish::Length { InferenceFinishReason::Length } else { InferenceFinishReason::Stop };
    InferenceChunk::Finish { finish_reason }
}

fn response_id(app: &App, api: Api) -> String {
    match api {
        Api::Messages => format!("msg_{}", app.random_hex(24)),
        Api::Responses => format!("resp_{}", app.random_hex(24)),
        Api::Chat => format!("chatcmpl-{}", app.random_hex(24)),
    }
}

/// A streamed reply: the gate and the start as on the chat route's stream (waiting with a comment, the client leaving
/// cancels), the reply's chunks into recipe's processor, its events out as SSE with their event names.
/// How a stream begins: waiting for the gate (its comment goes out first), with the gate's pass, or with the generation started.
enum Begin {
    Wait,
    Pass(Pass),
    Started(Gen),
}

/// Protocol 9: once an image request under a lease has gone, its records are held by its pixel source alone, so they go with it when
/// the prompt read ends, not at the request's end.
fn records_to_source(p: &mut Prepared) {
    if p.lease.is_some() {
        p.images = Arc::new(Vec::new());
    }
}

fn stream<T>(app: Arc<App>, api: Api, mut p: Prepared, cr: ConversationRequest, dump_req: Value, single_call: bool, begin: Begin) -> Response
where
    T: ProtocolRequest,
    ChunkOf<T>: Serialize + Send,
{
    let (tx, rx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let pass = match begin {
            Begin::Started(gen) => Err(gen),
            Begin::Pass(pass) => Ok(pass),
            Begin::Wait => {
                let why = if app.gate.held() { "the ring is lent to a development job" } else { "the engine is not connected" };
                let note = format!("waiting for the engine ({why}), up to {} s", app.gate.hold_limit().as_secs());
                if tx.send(Event::default().comment(note)).await.is_err() {
                    return;
                }
                tokio::select! {
                    r = app.gate.enter(&app.engine) => match r {
                        Ok(pass) => Ok(pass),
                        Err(r) => {
                            let e = refused(r);
                            return error_event(&tx, api, 0, e.0, &e.1, e.2).await;
                        }
                    },
                    _ = tx.closed() => return,
                }
            }
        };
        // an image request's start (its images' PLAN, a whole request's wait for room) ends when its client leaves: the work and the
        // wait are dropped with it
        let mut gen = match pass {
            Err(gen) => gen,
            Ok(pass) => tokio::select! {
                r = start(&app, &p, pass) => match r {
                    Ok(g) => {
                        records_to_source(&mut p);
                        g
                    }
                    Err(e) => return error_event(&tx, api, 0, e.0, &e.1, e.2).await,
                },
                _ = tx.closed() => return,
            },
        };
        dump(&app, &dump_req, &p, &gen);
        let id = response_id(&app, api);
        let calls = Arc::new(std::sync::Mutex::new(Calls { single: single_call, ..Calls::default() }));
        let generator = Watch::new(T::chunk_generator(&cr, id, p.model.clone()), &calls);
        let processor = StreamProcessor::new(generator, without_stops(&cr)).with_tokenizer(RecipeTokens(app.tok.clone()));
        let (itx, irx) = mpsc::unbounded_channel::<InferenceChunk>();
        let engine = std::sync::Mutex::new(None); // the engine's usage and the reply's stop string, set before its last chunks go to recipe
        let failed = AtomicBool::new(false); // the generation failed: its error event ends the stream, not recipe's finish
        let seq = AtomicU64::new(0); // the Responses stream's next sequence_number, for its error event
        gen.hold_done_end(); // the engine's end is recorded once recipe's verdict is in (finish_end below)
        let (fed, forwarded) = {
            let feed = feed(&mut gen, itx, &tx, &engine, &failed);
            let forward = forward::<T>(api, processor.into_protocol_stream(tokio_stream::wrappers::UnboundedReceiverStream::new(irx)), &tx, &engine, &failed, &calls, &seq);
            tokio::pin!(feed, forward);
            tokio::select! {
                // recipe's side ended first: an error there (an unreadable call, a reply recipe could not read) ends the reply now,
                // and the generation is dropped below with `feed` (its cancel goes to the engine, as when the client leaves); a
                // client that left ends `feed` too
                r = &mut forward => match r {
                    Err(e) => (Ok(()), Err(e)),
                    Ok(()) => ((&mut feed).await, Ok(())),
                },
                f = &mut feed => (f, (&mut forward).await),
            }
        };
        if forwarded.is_err() {
            gen.front_ends("recipe could not read the reply (or a tool call in it); the front ended it with the protocol's error");
        }
        gen.finish_end();
        drop(gen); // a generation still running is cancelled on the engine (`Gen`'s drop)
        let seq = seq.load(Ordering::SeqCst);
        // a failure ends the stream with the protocol's error event, once: the engine's first, else recipe's
        match (fed, forwarded) {
            (Err(e), _) => error_event(&tx, api, seq, e.status, e.kind, e.msg).await,
            (Ok(()), Err(e)) => error_event(&tx, api, seq, StatusCode::INTERNAL_SERVER_ERROR, "server_error", e).await,
            _ => {}
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let stream = futures_util::StreamExt::map(stream, Ok::<_, Infallible>);
    Sse::new(stream).keep_alive(KeepAlive::new().interval(KEEP_ALIVE)).into_response()
}

/// The reply's chunks into recipe's processor as the engine sends them; ends with the engine's usage and the finish, or
/// with the generation's error (`failed` set before recipe's input ends). The client leaving ends it early (dropping `gen`
/// cancels the request).
async fn feed(gen: &mut Gen, itx: mpsc::UnboundedSender<InferenceChunk>, tx: &mpsc::Sender<Event>, engine: &std::sync::Mutex<Option<(Usage, Option<String>, bool)>>, failed: &AtomicBool) -> Result<(), GenError> {
    let _ = itx.send(ready(gen));
    let (mut out, mut chunks) = (Vec::new(), Vec::new());
    loop {
        let end = tokio::select! {
            e = gen.next(&mut out) => e,
            _ = tx.closed() => return Ok(()),
        };
        out.clear();
        text_chunk(gen, &mut chunks);
        for c in chunks.drain(..) {
            let _ = itx.send(c);
        }
        match end {
            None => continue,
            Some(Ok((finish, usage))) => {
                *engine.lock().unwrap() = Some((usage, gen.stop_seq.clone(), gen.cut_by_limit));
                let _ = itx.send(last_chunk(finish));
                return Ok(());
            }
            Some(Err(e)) => {
                failed.store(true, Ordering::SeqCst);
                return Err(e);
            }
        }
    }
}

/// recipe's events out as SSE frames, each under its event name, then the protocol's closing data if it has one.
/// The event that carries the final usage gets the engine's (`final_usage`, `engine_usage`). After a failed generation
/// (`failed`) recipe's input ends without a finish and recipe still finishes the reply: nothing from that event on goes out,
/// the error event ends the stream.
///
/// A tool call no client may run (`Calls`, on /v1/messages and /v1/responses) ends the stream with the error event: a call the
/// parser ended unreadable right after the piece that ended it (its arguments then never parse, so no partial reader takes them
/// for a call), without waiting for the rest of the reply; a reply that finished inside its last call, not cut by the
/// engine's limit, before any event of its finish. A call the limit cut goes out as cut.
async fn forward<T>(
    api: Api,
    events: impl futures_util::Stream<Item = Result<ChunkOf<T>, deepseek_recipe::stream::StreamError>>,
    tx: &mpsc::Sender<Event>,
    engine: &std::sync::Mutex<Option<(Usage, Option<String>, bool)>>,
    failed: &AtomicBool,
    calls: &std::sync::Mutex<Calls>,
    seq: &AtomicU64,
) -> Result<(), String>
where
    T: ProtocolRequest,
    ChunkOf<T>: Serialize,
{
    let mut events = std::pin::pin!(events);
    let checked = api != Api::Chat; // chat sends a call as the parser wrote it (OpenAI: the client validates the arguments)
    let single = calls.lock().unwrap().single;
    while let Some(c) = events.next().await {
        let c = c.map_err(|e| format!("the reply could not be read: {e:?}"))?;
        let mut v = serde_json::to_value(&c).map_err(|e| e.to_string())?;
        if ends_reply(api, &mut v) && failed.load(Ordering::SeqCst) {
            return Ok(());
        }
        let ended = engine.lock().unwrap().clone();
        if checked && calls.lock().unwrap().open_at_the_end(ended.as_ref().is_some_and(|e| e.2)) {
            return Err(UNREADABLE.into());
        }
        if let (Some(u), Some((usage, _, _))) = (final_usage(api, &mut v), &ended) {
            engine_usage(api, u, usage);
        }
        echo_switch(api, single, &mut v);
        report_stop(api, &mut v, ended.as_ref().and_then(|(_, stop, _)| stop.as_deref()));
        if let Some(n) = v.get("sequence_number").and_then(Value::as_u64) {
            seq.store(n + 1, Ordering::SeqCst);
        }
        let data = v.to_string();
        let ev = match <T::Response as ProtocolResponse>::sse_event_name(&c) {
            Some(name) => Event::default().event(name).data(data),
            None => Event::default().data(data),
        };
        if tx.send(ev).await.is_err() {
            return Ok(()); // the client went away
        }
        if checked && calls.lock().unwrap().ended_unreadable() {
            return Err(UNREADABLE.into());
        }
    }
    if let Some(done) = <T::Response as ProtocolResponse>::sse_done_data() {
        let _ = tx.send(Event::default().data(done)).await;
    }
    Ok(())
}

/// Anthropic's error type for a status (its API's names); the OpenAI routes keep this server's own.
fn anthropic_type(status: StatusCode, kind: &str) -> &'static str {
    match status.as_u16() {
        400 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        _ if kind == "invalid_request_error" => "invalid_request_error",
        _ => "api_error",
    }
}

/// The `code` of a /v1/responses error: OpenAI's `context_length_exceeded` for a prompt past the window (clients that compact a
/// conversation look for it), else the error's kind.
fn responses_code<'a>(kind: &'a str, msg: &str) -> &'a str {
    if msg.starts_with(TOO_LONG) { "context_length_exceeded" } else { kind }
}

/// The `code` of a chat error: OpenAI's `context_length_exceeded` for a prompt past the window, as on /v1/responses, else the status.
fn chat_code(status: StatusCode, msg: &str) -> Value {
    if msg.starts_with(TOO_LONG) { json!("context_length_exceeded") } else { json!(status.as_u16()) }
}

fn error_body(api: Api, status: StatusCode, kind: &str, msg: &str) -> Value {
    match api {
        Api::Messages => json!({"type": "error", "error": {"type": anthropic_type(status, kind), "message": msg}}),
        // OpenAI's Responses error carries its code as a string, as the streamed error event does (`code: kind`)
        Api::Responses => json!({"error": {"message": msg, "type": kind, "param": null, "code": responses_code(kind, msg)}}),
        Api::Chat => json!({"error": {"message": msg, "type": kind, "param": null, "code": chat_code(status, msg)}}),
    }
}

fn api_error(api: Api, status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    (status, [("content-type", "application/json")], error_body(api, status, kind, &msg.into()).to_string()).into_response()
}

/// A generation's failure as the route's HTTP error: a 503 (the engine cannot run it now) carries Retry-After, as the gate's does.
fn gen_error(api: Api, e: GenError) -> Response {
    let mut resp = api_error(api, e.status, e.kind, e.msg);
    if e.status == StatusCode::SERVICE_UNAVAILABLE {
        resp.headers_mut().insert("retry-after", RETRY_AFTER_S.into());
    }
    resp
}

/// A failure after the stream has begun: Anthropic's `error` event, the Responses API's `error` event (OpenAI's Responses streaming
/// reference, https://developers.openai.com/api/reference/resources/responses/streaming-events: type, code, message, param and the
/// stream's next `sequence_number`, `seq`), or chat's error chunk.
async fn error_event(tx: &mpsc::Sender<Event>, api: Api, seq: u64, status: StatusCode, kind: &str, msg: impl Into<String>) {
    let msg = msg.into();
    let event = match api {
        Api::Messages => Event::default().event("error").data(error_body(api, status, kind, &msg).to_string()),
        Api::Responses => Event::default()
            .event("error")
            .data(json!({"type": "error", "code": responses_code(kind, &msg), "message": msg, "param": null, "sequence_number": seq}).to_string()),
        // OpenAI's chat stream has no event names: the error object as a data chunk, as the chat route sends it
        Api::Chat => Event::default().data(error_body(api, status, kind, &msg).to_string()),
    };
    let _ = tx.send(event).await;
    if api == Api::Chat {
        let _ = tx.send(Event::default().data("[DONE]")).await; // the chat route's stream always ends so
    }
}

#[cfg(test)]
#[path = "recipe_routes_test.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "recipe_parser_test.rs"]
mod parser_tests;
