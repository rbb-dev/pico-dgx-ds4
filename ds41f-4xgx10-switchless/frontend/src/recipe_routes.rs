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
//! What this file adds, and nothing else: the served name and its ablit alias; the server's sampling defaults where a
//! request names none (recipe would apply the official API's top_p rule); recipe's image token written as this server's
//! placeholder, and a placeholder typed in a message neutralised as on the chat route; recipe's image sources as the media
//! worker's records; the reply's text, its token counts and the engine's usage handed to recipe; each protocol's errors.

use super::*;
use deepseek_recipe::anthropic::MessagesRequest;
use deepseek_recipe::openai::ResponsesRequest;
use deepseek_recipe::request::{ConversationRequest, ConversionError, ConversionOptions, ModelVersion, ProtocolRequest, WebSearchBehavior};
use deepseek_recipe::response::{Accumulate, ProtocolResponse};
use deepseek_recipe::stream::{ChunkGenerator, InferenceChunk, InferenceFinishReason, PromptUsage, StreamProcessor};
use deepseek_recipe_core::multimodal::ImageSource;
use deepseek_recipe_encoding::dsv41::DeepseekV41Encoding;
use deepseek_recipe_encoding::PromptEncoding;
use futures_util::StreamExt;
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::sync::atomic::AtomicBool;

/// recipe's spelling of the image token (deepseek-recipe-core special_tokens.rs): id 129264, which this checkpoint's
/// tokenizer spells `<｜deepseek_image｜>`, the chat route's placeholder (`IMAGE_PLACEHOLDER`).
const RECIPE_IMAGE: &str = "<｜image｜>";

/// The protocol a route speaks, for its ids and its error bodies.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Api {
    Messages,
    Responses,
}

type ChunkOf<T> = <<<T as ProtocolRequest>::Response as ProtocolResponse>::ChunkGenerator as ChunkGenerator>::Chunk;

pub(super) async fn messages(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    serve::<MessagesRequest>(app, headers, body, Api::Messages).await
}

pub(super) async fn responses(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    serve::<ResponsesRequest>(app, headers, body, Api::Responses).await
}

/// Anthropic's token count: the prompt the request would render, tokenised (an image counts as its one placeholder: its
/// rows are known only once the media worker has read it).
pub(super) async fn count_tokens(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    let api = Api::Messages;
    if check_auth(&app, &headers).is_err() {
        return api_error(api, StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key");
    }
    let (cr, _) = match convert::<MessagesRequest>(&app.cfg, &body, &app.repair) {
        Ok(c) => c,
        Err(r) => return api_error(api, r.0, &r.1, r.2),
    };
    let (prompt, _) = match render(&cr) {
        Ok(r) => r,
        Err(e) => return api_error(api, StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let app2 = app.clone();
    match tokio::task::spawn_blocking(move || app2.tok.encode_parallel(&prompt, app2.cfg.tokenize_threads).len()).await {
        Ok(n) => (StatusCode::OK, [("content-type", "application/json")], json!({"input_tokens": n}).to_string()).into_response(),
        Err(e) => api_error(api, StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()),
    }
}

/// The request as recipe converts it, with what the conversion does not carry: the served name (and whether it asked
/// for the ablit path), the dashboard's key label, the sampling as this server sets it, and the body for --dump-dir.
struct Asked {
    model: String,
    ablit: Option<bool>,
    key_label: String,
    temperature: f32,
    top_p: f32,
    dump: Value,
}

/// recipe's conversion settings for this server: its served names, its thinking default and reply cap; a server-side
/// web search tool (which this server does not run) is dropped from the request rather than refused.
fn options(cfg: &ServerConfig) -> ConversionOptions {
    let mut names = vec![(cfg.model_name.clone(), ModelVersion::DeepseekV41Flash)];
    if cfg.ablit_alias {
        names.push((format!("{}-ablit", cfg.model_name), ModelVersion::DeepseekV41Flash));
    }
    ConversionOptions::new()
        .with_model_versions_by_name(names)
        .with_default_thinking_mode(cfg.default_thinking)
        .with_thinking_max_tokens_upper_bound(cfg.max_tokens_cap)
        .with_non_thinking_max_tokens_upper_bound(cfg.max_tokens_cap)
        .with_messages_web_search(WebSearchBehavior::Drop)
        .with_responses_web_search(WebSearchBehavior::Drop)
}

fn convert<T: ProtocolRequest + DeserializeOwned>(
    cfg: &ServerConfig,
    body: &[u8],
    repair: &crate::repair::LoopRepair,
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
    let mut temperature = fnum("temperature").map_err(bad)?.map_or(cfg.default_temperature, |t| t as f32);
    let mut top_p = fnum("top_p").map_err(bad)?.map_or(cfg.default_top_p, |t| t as f32);
    if !(0.0..=100.0).contains(&temperature) || !(0.0..=1.0).contains(&top_p) {
        return Err(bad("temperature must be >= 0 and top_p in [0, 1]".into()));
    }
    if top_p == 0.0 {
        temperature = 0.0;
        top_p = 1.0;
    }
    let dump = if cfg.dump_dir.is_some() { req.clone() } else { Value::Null };
    req.as_object_mut().unwrap().insert("model".into(), json!(model));
    let typed: T = serde_json::from_value(req).map_err(|e| bad(format!("invalid request body: {e}")))?;
    let cr = typed.convert(options(cfg)).map_err(|e: ConversionError| {
        let status = StatusCode::from_u16(e.status_code()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let r = e.into_error_response();
        ApiError(status, r.error.r#type, r.error.message)
    })?;
    Ok((cr, Asked { model, ablit, key_label, temperature, top_p, dump }))
}

/// The prompt as recipe renders it, in this server's spelling, and the media worker's image records in prompt order.
fn render(cr: &ConversationRequest) -> Result<(String, Vec<Value>), String> {
    let rendered = DeepseekV41Encoding::new().render_conversation(&cr.conversation);
    let prompt = respell(&rendered.prompt, &rendered.special_ranges)?;
    let images = rendered
        .image_sources
        .iter()
        .map(|s| match s {
            ImageSource::DataUrl { data_url, .. } => Ok(json!({"type": "image", "url": data_url})),
            ImageSource::Url { url, .. } => Ok(json!({"type": "image", "url": url})),
            ImageSource::Bytes { path, .. } => Err(format!("{path}: an image given as bytes is not taken here; send a data URL or an http(s) URL")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if images.len() > crate::vision::MAX_IMAGES {
        return Err(format!("at most {} images per request", crate::vision::MAX_IMAGES));
    }
    Ok((prompt, images))
}

/// recipe's image token becomes this server's placeholder; the placeholder written inside a message's text becomes the
/// harmless `<|deepseek_image|>`, as the chat route does before encoding (`neutralize_image_placeholder`), so that the
/// placeholders the media worker's rows replace are exactly the images. `special` are recipe's special-token byte ranges.
pub(super) fn respell(prompt: &str, special: &[std::ops::Range<usize>]) -> Result<String, String> {
    let mut out = String::with_capacity(prompt.len() + 64);
    let mut at = 0;
    let plain = |s: &str, out: &mut String| out.push_str(&s.replace(crate::encoding::IMAGE_PLACEHOLDER, "<|deepseek_image|>"));
    for r in special {
        let (Some(before), Some(tok)) = (prompt.get(at..r.start), prompt.get(r.clone())) else {
            return Err("the rendered prompt's special ranges do not fit it".into());
        };
        plain(before, &mut out);
        out.push_str(if tok == RECIPE_IMAGE { crate::encoding::IMAGE_PLACEHOLDER } else { tok });
        at = r.end;
    }
    plain(prompt.get(at..).ok_or("the rendered prompt's special ranges do not fit it")?, &mut out);
    Ok(out)
}

async fn serve<T>(app: Arc<App>, headers: HeaderMap, body: Bytes, api: Api) -> Response
where
    T: ProtocolRequest + DeserializeOwned,
    ChunkOf<T>: Serialize + Send,
{
    if check_auth(&app, &headers).is_err() {
        return api_error(api, StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key");
    }
    let (cr, asked) = match convert::<T>(&app.cfg, &body, &app.repair) {
        Ok(c) => c,
        Err(r) => return api_error(api, r.0, &r.1, r.2),
    };
    drop(body);
    let (prompt, images) = match render(&cr) {
        Ok(r) => r,
        Err(e) => return api_error(api, StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let io = &cr.inference_options;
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
        top_k: 0,
        seed: io.seed,
        stops: cr.parsing_options.stop_sequences.clone(),
        stop_ids: Vec::new(),
        ignore_eos: false,
        images,
        rows_held: None,
        model: asked.model.clone(),
        key_label: asked.key_label.clone(),
        ablit: asked.ablit,
        raw: true,
    };
    if let Err(refusal) = hold_image_rows(&app.cfg, &app.image_rows, &mut p) {
        return refusal;
    }
    if p.stream && !app.gate.open(app.engine.info().is_some()) {
        return stream::<T>(app, api, p, cr, asked.dump, None);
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
        return stream::<T>(app, api, p, cr, asked.dump, Some(pass));
    }
    // not streamed: the whole reply's chunks, then recipe's processor over them into the protocol's response
    let mut gen = match start(&app, &p, pass).await {
        Ok(g) => g,
        Err(e) => return api_error(api, e.0, &e.1, e.2),
    };
    dump(&app, &asked.dump, &p, &gen);
    let mut chunks = vec![ready(&gen)];
    let mut out = Vec::new();
    let (finish, usage) = loop {
        let end = gen.next(&mut out).await;
        out.clear();
        text_chunk(&mut gen, &mut chunks);
        match end {
            None => continue,
            Some(Ok(x)) => break x,
            Some(Err(e)) => return api_error(api, e.status, e.kind, e.msg),
        }
    };
    chunks.push(last_chunk(finish));
    let id = response_id(&app, api);
    let mut response = T::Response::new(id.clone(), p.model.clone(), now_secs(), usage.prompt, usage.cached as usize);
    let processor = StreamProcessor::new(T::chunk_generator(&cr, id, p.model.clone()), without_stops(&cr)).with_tokenizer(RecipeTokens(app.tok.clone()));
    let mut events = std::pin::pin!(processor.into_protocol_stream(tokio_stream::iter(chunks)));
    while let Some(c) = events.next().await {
        match c {
            Ok(c) => response.accumulate(c),
            Err(e) => return api_error(api, StatusCode::INTERNAL_SERVER_ERROR, "server_error", format!("the reply could not be read: {e:?}")),
        }
    }
    // a call whose arguments could not be read is no call a client may run (Anthropic's SDK throws on one); one the length limit
    // cut stays max_tokens with the call as cut, as Anthropic answers
    if response.unreadable_tool_input() && finish != Finish::Length {
        return api_error(api, StatusCode::INTERNAL_SERVER_ERROR, "server_error", "the model wrote a tool call whose arguments could not be read");
    }
    let mut body = match serde_json::to_value(&response) {
        Ok(v) => v,
        Err(e) => return api_error(api, StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()),
    };
    if let Some(u) = body.get_mut("usage") {
        engine_usage(api, u, &usage);
    }
    report_stop(api, &mut body, gen.stop_seq.as_deref());
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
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

    fn is_special_token(&self, id: u32) -> bool {
        self.0.is_added(id)
    }

    /// From the bytes: a lead byte at most three bytes back whose character is longer than what follows it.
    fn ends_inside_a_character(&self, ids: &[u32]) -> Option<bool> {
        let b = self.0.decode_bytes(ids);
        for back in 1..=b.len().min(3) {
            let c = b[b.len() - back];
            if c & 0xC0 == 0x80 {
                continue; // a continuation byte: its lead is further back
            }
            let need = match c {
                0xF0.. => 4,
                0xE0.. => 3,
                0xC0.. => 2,
                _ => 1,
            };
            return Some(back < need);
        }
        Some(false)
    }
}

/// The engine's prompt usage written over recipe's in a protocol's usage object (`u`). recipe reports the prompt usage of its
/// first `Ready` only, the plan made before the engine said what it reused (a fork, a lost prefix, an image: the engine's
/// cached count differs), so the counts the client and the gateway bill by are put right here: Anthropic's `input_tokens`
/// (the prompt less what was read from cache) and `cache_read_input_tokens`; Responses' `input_tokens`, its cached tokens,
/// the reasoning tokens and the total.
fn engine_usage(api: Api, u: &mut Value, usage: &Usage) {
    let Some(u) = u.as_object_mut() else { return };
    let (prompt, cached) = (usage.prompt as u64, usage.cached as u64);
    match api {
        Api::Messages => {
            u.insert("input_tokens".into(), json!(prompt.saturating_sub(cached)));
            u.insert("cache_read_input_tokens".into(), json!(cached));
        }
        Api::Responses => {
            u.insert("input_tokens".into(), json!(prompt));
            u.insert("input_tokens_details".into(), json!({"cached_tokens": cached}));
            if let Some(d) = u.get_mut("output_tokens_details").and_then(Value::as_object_mut) {
                d.insert("reasoning_tokens".into(), json!(usage.reasoning));
            }
            let output = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
            u.insert("total_tokens".into(), json!(prompt + output));
        }
    }
}

/// The usage object of a stream's event that carries the reply's final usage: Anthropic's `message_delta`, Responses'
/// `response.completed` / `response.incomplete` (the earlier events carry the plan or none).
fn final_usage(api: Api, ev: &mut Value) -> Option<&mut Value> {
    let kind = ev.get("type").and_then(Value::as_str).unwrap_or("").to_string();
    match (api, kind.as_str()) {
        (Api::Messages, "message_delta") => ev.get_mut("usage"),
        (Api::Responses, "response.completed" | "response.incomplete") => ev.get_mut("response").and_then(|r| r.get_mut("usage")),
        _ => None,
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
/// tokens stay apart; recipe counts them), and after a stop string the text that passed of the id it ended inside, with the
/// count of the ids it ended.
fn text_chunk(gen: &mut Gen, chunks: &mut Vec<InferenceChunk>) {
    let Some(ids) = gen.take_raw_ids() else { return };
    if !ids.is_empty() {
        chunks.push(InferenceChunk::Tokens { token_ids: ids, logprobs: None });
    }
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
    }
}

/// A streamed reply: the gate and the start as on the chat route's stream (waiting with a comment, the client leaving
/// cancels), the reply's chunks into recipe's processor, its events out as SSE with their event names.
fn stream<T>(app: Arc<App>, api: Api, p: Prepared, cr: ConversationRequest, dump_req: Value, pass: Option<Pass>) -> Response
where
    T: ProtocolRequest,
    ChunkOf<T>: Serialize + Send,
{
    let (tx, rx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let pass = match pass {
            Some(pass) => pass,
            None => {
                let why = if app.gate.held() { "the ring is lent to a development job" } else { "the engine is not connected" };
                let note = format!("waiting for the engine ({why}), up to {} s", app.gate.hold_limit().as_secs());
                if tx.send(Event::default().comment(note)).await.is_err() {
                    return;
                }
                tokio::select! {
                    r = app.gate.enter(&app.engine) => match r {
                        Ok(pass) => pass,
                        Err(r) => {
                            let e = refused(r);
                            return error_event(&tx, api, e.0, &e.1, e.2).await;
                        }
                    },
                    _ = tx.closed() => return,
                }
            }
        };
        let mut gen = match start(&app, &p, pass).await {
            Ok(g) => g,
            Err(e) => return error_event(&tx, api, e.0, &e.1, e.2).await,
        };
        dump(&app, &dump_req, &p, &gen);
        let id = response_id(&app, api);
        let processor = StreamProcessor::new(T::chunk_generator(&cr, id, p.model.clone()), without_stops(&cr)).with_tokenizer(RecipeTokens(app.tok.clone()));
        let (itx, irx) = mpsc::unbounded_channel::<InferenceChunk>();
        let engine = std::sync::Mutex::new(None); // the engine's usage and the reply's stop string, set before its last chunks go to recipe
        let failed = AtomicBool::new(false); // the generation failed: its error event ends the stream, not recipe's finish
        let feed = feed(&mut gen, itx, &tx, &engine, &failed);
        let forward = forward::<T>(api, processor.into_protocol_stream(tokio_stream::wrappers::UnboundedReceiverStream::new(irx)), &tx, &engine, &failed);
        let (fed, forwarded) = tokio::join!(feed, forward);
        // a failure ends the stream with the protocol's error event, once: the engine's first, else recipe's
        match (fed, forwarded) {
            (Err(e), _) => error_event(&tx, api, e.status, e.kind, e.msg).await,
            (Ok(()), Err(e)) => error_event(&tx, api, StatusCode::INTERNAL_SERVER_ERROR, "server_error", e).await,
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
async fn feed(gen: &mut Gen, itx: mpsc::UnboundedSender<InferenceChunk>, tx: &mpsc::Sender<Event>, engine: &std::sync::Mutex<Option<(Usage, Option<String>)>>, failed: &AtomicBool) -> Result<(), GenError> {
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
                *engine.lock().unwrap() = Some((usage, gen.stop_seq.clone()));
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
async fn forward<T>(
    api: Api,
    events: impl futures_util::Stream<Item = Result<ChunkOf<T>, deepseek_recipe::stream::StreamError>>,
    tx: &mpsc::Sender<Event>,
    engine: &std::sync::Mutex<Option<(Usage, Option<String>)>>,
    failed: &AtomicBool,
) -> Result<(), String>
where
    T: ProtocolRequest,
    ChunkOf<T>: Serialize,
{
    let mut events = std::pin::pin!(events);
    while let Some(c) = events.next().await {
        let c = c.map_err(|e| format!("the reply could not be read: {e:?}"))?;
        let mut v = serde_json::to_value(&c).map_err(|e| e.to_string())?;
        if final_usage(api, &mut v).is_some() && failed.load(Ordering::SeqCst) {
            return Ok(());
        }
        let ended = engine.lock().unwrap().clone();
        if let (Some(u), Some((usage, _))) = (final_usage(api, &mut v), &ended) {
            engine_usage(api, u, usage);
        }
        report_stop(api, &mut v, ended.as_ref().and_then(|(_, stop)| stop.as_deref()));
        let data = v.to_string();
        let ev = match <T::Response as ProtocolResponse>::sse_event_name(&c) {
            Some(name) => Event::default().event(name).data(data),
            None => Event::default().data(data),
        };
        if tx.send(ev).await.is_err() {
            return Ok(()); // the client went away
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

fn error_body(api: Api, status: StatusCode, kind: &str, msg: &str) -> Value {
    match api {
        Api::Messages => json!({"type": "error", "error": {"type": anthropic_type(status, kind), "message": msg}}),
        Api::Responses => json!({"error": {"message": msg, "type": kind, "param": null, "code": status.as_u16()}}),
    }
}

fn api_error(api: Api, status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    (status, [("content-type", "application/json")], error_body(api, status, kind, &msg.into()).to_string()).into_response()
}

/// A failure after the stream has begun: Anthropic's `error` event, or the Responses API's `error` event.
async fn error_event(tx: &mpsc::Sender<Event>, api: Api, status: StatusCode, kind: &str, msg: impl Into<String>) {
    let msg = msg.into();
    let data = match api {
        Api::Messages => error_body(api, status, kind, &msg),
        Api::Responses => json!({"type": "error", "code": kind, "message": msg, "param": null}),
    };
    let _ = tx.send(Event::default().event("error").data(data.to_string())).await;
}
