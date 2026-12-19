//! The chat route's translation onto recipe's request (`chat_prepass`), and recipe's reading of what it writes: the thinking
//! switches and efforts, the prefix continuation, the image count, the rendered prompt and the served name.
//!
//! Each test reads two things: the fields chat_prepass writes (`thinking {type}` and `reasoning_effort` as low / high / max, nothing
//! for a request that names no switch and no effort), and what recipe makes of them (its thinking mode, its reasoning effort and the
//! prompt it renders: "Reasoning Effort: 50 / 75 / 100" and the opened reasoning).

use super::*;
use deepseek_recipe_core::conversation::ReasoningEffort;

/// The served front-end's settings (recipe renders the served 1017 format), thinking off unless a request asks.
fn cfg() -> ServerConfig {
    super::super::tests::cfg()
}

/// A server started with --thinking.
fn cfg_thinking() -> ServerConfig {
    ServerConfig { default_thinking: true, ..cfg() }
}

fn request() -> Value {
    json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
}

/// What the chat route makes of a request, up to its prompt.
pub(crate) struct Answer {
    /// `thinking.type` as chat_prepass wrote it; None: it wrote no switch
    thinking: Option<String>,
    /// `reasoning_effort` as chat_prepass wrote it
    effort: Option<String>,
    /// recipe's thinking mode and reasoning effort
    thinks: bool,
    level: Option<ReasoningEffort>,
    prompt: String,
    /// recipe's special ranges of `prompt`
    ranges: Vec<std::ops::Range<usize>>,
    pub(crate) images: Vec<Value>,
    extras: ChatExtras,
    cr: ConversationRequest,
    asked: Asked,
}

/// chat_prepass, then recipe's conversion and rendering, as `serve` runs them for the chat route.
pub(crate) fn answer(cfg: &ServerConfig, req: &Value) -> Result<Answer, String> {
    let mut r = req.clone();
    let extras = chat_prepass(&mut r, cfg.max_tokens_cap, cfg.default_thinking)?;
    let thinking = r.get("thinking").map(|t| t["type"].as_str().unwrap_or("(not a string)").to_string());
    let effort = r.get("reasoning_effort").map(|e| e.as_str().unwrap_or("(not a string)").to_string());
    let body = serde_json::to_vec(&r).unwrap();
    let repair = crate::repair::LoopRepair::new(false, None);
    let (cr, asked) = convert::<ChatCompletionRequest>(cfg, &body, &repair, Api::Chat).map_err(|e| e.2)?;
    let tok = crate::tokenizer::synthetic::tokenizer();
    let (rendered, images) = render(&cr, &tok).map_err(|e| e.2)?;
    clean_prompt_invariant(&tok, &body, &rendered);
    Ok(Answer { thinking, effort, thinks: cr.conversation.thinking_mode, level: cr.conversation.reasoning_effort, prompt: rendered.text, ranges: rendered.ranges, images, extras, cr, asked })
}

/// A guard on every prompt these tests render: where the request quotes no control token's spelling, recipe's special ranges are
/// exactly the added tokens a whole-text encoding finds, and the prompt's ids are those of that encoding. So for such a prompt the
/// ranges change no id, and a renderer that marked a template token as plain text (or text as a token) is caught here.
fn clean_prompt_invariant(tok: &crate::tokenizer::Tokenizer, body: &[u8], rendered: &Rendered) {
    let body = String::from_utf8_lossy(body);
    let mut spellings = crate::tokenizer::synthetic::ADDED.iter().copied().chain(crate::tokenizer::synthetic::EXTRA.iter().map(|&(s, _)| s));
    if spellings.any(|s| body.contains(s)) {
        return;
    }
    let spans: Vec<std::ops::Range<usize>> = tok.added_spans(&rendered.text).into_iter().map(|(a, e)| a..e).collect();
    assert_eq!(spans, rendered.ranges, "the special ranges are the template's tokens: {}", rendered.text);
    assert_eq!(tok.encode_ids(&rendered.text, &rendered.ranges), Ok(tok.encode(&rendered.text)), "{}", rendered.text);
}

/// An effort budget (1-100, effort_budget's reading of what a request names) as recipe's level, the name chat_prepass writes for
/// it, and the score recipe renders for that level: 1-62 low (50), 63-87 high (75), 88-100 max (100).
fn level(budget: i64) -> (&'static str, ReasoningEffort, u32) {
    match budget {
        88..=100 => ("max", ReasoningEffort::Max, 100),
        63..=87 => ("high", ReasoningEffort::High, 75),
        1..=62 => ("low", ReasoningEffort::Low, 50),
        b => panic!("no level for the budget {b}"),
    }
}

/// Answered without thinking: recipe reads no thinking and no effort, the prompt has no effort line and does not open a reasoning.
fn assert_chat(a: &Answer, what: &str) {
    assert!(!a.thinks && a.level.is_none() && a.effort.is_none(), "{what}: thinks {} level {:?} written effort {:?}", a.thinks, a.level, a.effort);
    assert!(!a.prompt.contains("Reasoning Effort:") && !a.prompt.ends_with("<think>"), "{what}: {}", a.prompt);
}

/// Answered with thinking at `budget`: recipe's level for it, that level's line in the prompt, the prompt opening the reasoning.
fn assert_thinks(a: &Answer, budget: i64, what: &str) {
    let (_, l, score) = level(budget);
    assert!(a.thinks && a.level == Some(l), "{what}: thinks {} level {:?}, wants {l:?} (budget {budget})", a.thinks, a.level);
    assert!(a.prompt.contains(&format!("Reasoning Effort: {score} ")) && a.prompt.ends_with("<think>"), "{what}: wants {score}: {}", a.prompt);
}

fn with(req: &Value, extra: Value) -> Value {
    let mut r = req.clone();
    r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    r
}

/// Every budget 1-100 is written as its nearest level, and recipe reads that level.
#[test]
fn chat_effort_budgets_map_to_recipes_levels() {
    for b in 1..=100i64 {
        let a = answer(&cfg(), &with(&request(), json!({"reasoning_effort": b}))).unwrap();
        assert_eq!((a.thinking.as_deref(), a.effort.as_deref()), (Some("enabled"), Some(level(b).0)), "{b}");
        assert_thinks(&a, b, &b.to_string());
    }
    for (b, name) in [(1, "low"), (62, "low"), (63, "high"), (87, "high"), (88, "max"), (100, "max")] {
        assert_eq!(level(b).0, name, "the boundaries");
    }
}

/// What the chat route took before, at the top level and through the aliases: the same budget, as its level.
#[test]
fn chat_efforts_keep_their_earlier_values() {
    let cfg = cfg();
    for (v, budget) in [
        (json!("low"), 50), (json!("medium"), 75), (json!("high"), 75), (json!("xhigh"), 75), (json!("max"), 100), (json!("HIGH"), 75),
        (json!(" Max "), 100), (json!(40), 40), (json!("40"), 40), (json!(0.3), 30), (json!(1), 1), (json!(100), 100), (json!(0.5), 50),
        (json!(80.0), 80), (json!("0.5"), 50), (json!("1"), 100), (json!(1.0), 100), (json!("minimal"), 1), (json!("ultra"), 95),
    ] {
        for field in ["top", "template", "reasoning"] {
            let mut r = request();
            match field {
                "top" => r["reasoning_effort"] = v.clone(),
                "template" => r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": v}),
                _ => r["reasoning"] = json!({"effort": v}),
            }
            let a = answer(&cfg, &r).unwrap_or_else(|e| panic!("{field} {v}: {e}"));
            assert_eq!((a.thinking.as_deref(), a.effort.as_deref()), (Some("enabled"), Some(level(budget).0)), "{field} {v}");
            assert_thinks(&a, budget, &format!("{field} {v}"));
        }
    }
}

#[test]
fn chat_thinking_is_off_unless_asked() {
    // the server default: a request with no thinking field is answered in chat mode, and nothing is written for it
    let a = answer(&cfg(), &request()).unwrap();
    assert_eq!((a.thinking.as_deref(), a.effort.as_deref()), (None, None));
    assert_chat(&a, "silent");
    // a request can still ask for it: by an effort, or by a switch (at the default effort, recipe's high: 75)
    let a = answer(&cfg(), &with(&request(), json!({"reasoning_effort": "high"}))).unwrap();
    assert_eq!((a.thinking.as_deref(), a.effort.as_deref()), (Some("enabled"), Some("high")));
    assert_thinks(&a, 75, "effort high");
    let a = answer(&cfg(), &with(&request(), json!({"chat_template_kwargs": {"thinking": true}}))).unwrap();
    assert_eq!((a.thinking.as_deref(), a.effort.as_deref()), (Some("enabled"), None));
    assert_thinks(&a, 75, "template thinking");
    // --thinking makes it the server-wide default, and a request can still switch it off
    let a = answer(&cfg_thinking(), &request()).unwrap();
    assert_eq!((a.thinking.as_deref(), a.effort.as_deref()), (None, None), "recipe applies the served default");
    assert_thinks(&a, 75, "silent under --thinking");
    let a = answer(&cfg_thinking(), &with(&request(), json!({"reasoning_effort": "none"}))).unwrap();
    assert_eq!((a.thinking.as_deref(), a.effort.as_deref()), (Some("disabled"), None));
    assert_chat(&a, "none under --thinking");
}

#[test]
fn chat_default_thinking_and_named_efforts() {
    let cfg = cfg_thinking();
    assert_thinks(&answer(&cfg, &request()).unwrap(), 75, "silent");
    for &(name, budget) in EFFORT_LEVELS {
        let a = answer(&cfg, &with(&request(), json!({"reasoning_effort": name}))).unwrap();
        if name == "none" {
            assert_eq!(a.thinking.as_deref(), Some("disabled"));
            assert_chat(&a, name);
        } else {
            let budget = budget.unwrap_or(75);
            assert_eq!((a.thinking.as_deref(), a.effort.as_deref()), (Some("enabled"), Some(level(budget).0)), "{name}");
            assert_thinks(&a, budget, name);
        }
    }
}

#[test]
fn chat_effort_validation_and_precedence() {
    for bad in [json!("banana"), json!("hihg"), json!(""), json!(true), json!(0), json!(101), json!([]), json!({})] {
        let r = with(&request(), json!({"reasoning_effort": bad, "chat_template_kwargs": {"thinking": false}}));
        let error = answer(&cfg(), &r).err().expect("an invalid effort fails even with thinking off");
        assert!(error.contains("allowed values: none, minimal, low, medium, high, xhigh, ultra, max"), "{error}");
    }
    let mut r = with(&request(), json!({"reasoning_effort": "none", "chat_template_kwargs": {"thinking": true, "reasoning_effort": "max"}}));
    assert_chat(&answer(&cfg(), &r).unwrap(), "effort none against a template switch and max");
    // an explicit off-switch wins over an effort
    r["reasoning_effort"] = json!("minimal");
    r["chat_template_kwargs"] = json!({"thinking": false});
    assert_chat(&answer(&cfg(), &r).unwrap(), "template off against minimal");
    assert_chat(&answer(&cfg_thinking(), &r).unwrap(), "template off against minimal, under --thinking");
    r["chat_template_kwargs"] = json!({"reasoning_effort": "banana"});
    assert!(answer(&cfg(), &r).is_err());
}

#[test]
fn chat_thinking_field_is_honoured() {
    for cfg in [cfg(), cfg_thinking()] {
        // disabled switches thinking off whatever the server default, and whatever else asks for it
        for off in [
            json!({"thinking": {"type": "disabled"}}),
            json!({"thinking": false}),
            json!({"thinking": {"type": "disabled"}, "reasoning_effort": "high"}),
            json!({"thinking": {"type": "disabled"}, "chat_template_kwargs": {"thinking": true}}),
            json!({"thinking": {"type": "disabled"}, "reasoning": {"enabled": true, "effort": "max"}}),
            // and so does every other off-switch, against the request's own "enabled"
            json!({"thinking": {"type": "enabled"}, "reasoning_effort": "none"}),
            json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"thinking": false}}),
            json!({"thinking": true, "chat_template_kwargs": {"enable_thinking": false}}),
            json!({"thinking": true, "reasoning": {"enabled": false}}),
        ] {
            let a = answer(&cfg, &with(&request(), off.clone())).unwrap();
            assert_eq!(a.thinking.as_deref(), Some("disabled"), "{off}");
            assert_chat(&a, &off.to_string());
        }
        // enabled switches it on, at the default effort or the one the request names
        for (on, budget, written) in [
            (json!({"thinking": {"type": "enabled"}}), 75, None),
            (json!({"thinking": true}), 75, None),
            (json!({"thinking": {"type": "enabled", "budget_tokens": 2048}}), 75, None),
            (json!({"thinking": {"type": "enabled"}, "reasoning_effort": "max"}), 100, Some("max")),
            (json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"reasoning_effort": 40}}), 40, Some("low")),
        ] {
            let a = answer(&cfg, &with(&request(), on.clone())).unwrap();
            assert_eq!((a.thinking.as_deref(), a.effort.as_deref()), (Some("enabled"), written), "{on}");
            assert_thinks(&a, budget, &on.to_string());
        }
        // no opinion: nothing written, the server default
        for auto in [json!({"thinking": {"type": "auto"}}), json!({"thinking": {"type": "adaptive"}}), json!({"thinking": null}), json!({"thinking": {}})] {
            let a = answer(&cfg, &with(&request(), auto.clone())).unwrap();
            assert_eq!((a.thinking.as_deref(), a.effort.as_deref()), (None, None), "{auto}");
            if cfg.default_thinking {
                assert_thinks(&a, 75, &auto.to_string());
            } else {
                assert_chat(&a, &auto.to_string());
            }
        }
        // a typo fails loudly instead of being ignored
        for bad in [json!({"thinking": {"type": "banana"}}), json!({"thinking": "sometimes"}), json!({"thinking": 1}), json!({"thinking": {"type": true}})] {
            let e = answer(&cfg, &with(&request(), bad.clone())).err().unwrap_or_else(|| panic!("{bad} must fail"));
            assert!(e.contains("allowed values: enabled, disabled, auto"), "{e}");
        }
    }
}

/// The chat route's rule without its value checks, kept as the reference for the matrix below: whether a request thinks and the
/// effort written into its prompt. It refuses no value and does not read `thinking`.
fn main_rule(cfg: &ServerConfig, req: &Value) -> (bool, i64) {
    fn effort_budget(v: Option<&Value>, default: i64) -> i64 {
        match v {
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "low" => 50,
                "high" | "xhigh" => 75,
                "max" => 100,
                t => t.parse::<f64>().ok().map_or(default, |f| effort_budget(Some(&json!(f)), default)),
            },
            Some(n @ Value::Number(_)) => {
                let s = n.as_number().unwrap().to_string();
                let f = num_f64(n).unwrap_or(f64::NAN);
                if !s.contains(['.', 'e', 'E']) {
                    let i = f as i64;
                    if (1..=100).contains(&i) {
                        i
                    } else {
                        default
                    }
                } else if (0.0..=1.0).contains(&f) {
                    ((f * 100.0).round() as i64).clamp(1, 100)
                } else if (1.0..=100.0).contains(&f) {
                    f.round() as i64
                } else {
                    default
                }
            }
            _ => default,
        }
    }
    let r = req.as_object().unwrap();
    let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
    let reasoning = r.get("reasoning").and_then(Value::as_object);
    let top_effort = r.get("reasoning_effort").filter(|v| !v.is_null());
    let thinking = if let Some(v) = ctk.and_then(|c| c.get("thinking")).filter(|v| !v.is_null()) {
        truthy(Some(v))
    } else if let Some(v) = ctk.and_then(|c| c.get("enable_thinking")).filter(|v| !v.is_null()) {
        truthy(Some(v))
    } else if let Some(e) = top_effort.or_else(|| reasoning.and_then(|x| x.get("effort")).filter(|v| !v.is_null())) {
        e.as_str() != Some("none")
    } else if let Some(v) = reasoning.and_then(|x| x.get("enabled")).filter(|v| !v.is_null()) {
        truthy(Some(v))
    } else {
        cfg.default_thinking
    };
    let effort_src = ctk
        .and_then(|c| c.get("reasoning_effort"))
        .filter(|v| !v.is_null())
        .or(top_effort)
        .or_else(|| reasoning.and_then(|x| x.get("effort").or_else(|| x.get("reasoning_effort"))).filter(|v| !v.is_null()));
    (thinking, effort_budget(effort_src, 75))
}

/// Every combination of the fields that say whether and how much to think, each with the values main took, under each server
/// default: the answer is main's (the same mode, main's effort as its level), with the two rules that are new and nothing else:
///   1. an explicit off-switch always wins (main let some on-switches win over some off-switches);
///   2. the request's own `thinking` field, which main did not read, is a switch.
/// In recipe's fields: a request that names no switch and no effort gets nothing written (recipe's default, the server's), one
/// that names one gets `thinking {type}`, and with thinking on and an effort named, that effort's level.
#[test]
fn chat_thinking_and_effort_as_on_main_for_every_combination() {
    let field = [None, Some(json!({"type": "enabled"})), Some(json!({"type": "disabled"})), Some(json!(true)), Some(json!(false)), Some(json!({"type": "auto"}))];
    let flags = [None, Some(true), Some(false)];
    let template_efforts = [None, Some(json!(40)), Some(json!("none")), Some(json!("high"))];
    let top_efforts = [
        None, Some(Value::Null), Some(json!("none")), Some(json!("low")), Some(json!("medium")), Some(json!("high")), Some(json!("xhigh")),
        Some(json!("max")), Some(json!("HIGH")), Some(json!(" Max ")), Some(json!(40)), Some(json!("40")), Some(json!(0.5)), Some(json!(1)),
        Some(json!(100)), Some(json!(80.0)), Some(json!("1")),
    ];
    let reasonings = [
        None, Some(json!({"enabled": true})), Some(json!({"enabled": false})), Some(json!({"effort": "high"})), Some(json!({"effort": "none"})),
        Some(json!({"reasoning_effort": "low"})), Some(json!({"reasoning_effort": "none"})), Some(json!({"effort": null, "reasoning_effort": 30})),
        Some(json!({"enabled": true, "effort": "max"})), Some(json!({"enabled": false, "effort": "max"})),
    ];
    let is_none = |v: &Value| v.as_str() == Some("none");
    let given = |v: &Value| !v.is_null();
    let (mut cases, mut same_as_main, mut off_won, mut field_on, mut main_chat, mut silent) = (0, 0, 0, 0, 0, 0);
    // chat_prepass reads every budget against 75, recipe's default effort (high); --effort is not one of its inputs
    for default_thinking in [false, true] {
        let cfg = ServerConfig { default_thinking, ..cfg() };
        for f in &field {
            for t in flags {
                for e in flags {
                    for te in &template_efforts {
                        for top in &top_efforts {
                            for re in &reasonings {
                                let mut r = request();
                                let mut ctk = serde_json::Map::new();
                                if let Some(t) = t {
                                    ctk.insert("thinking".into(), json!(t));
                                }
                                if let Some(e) = e {
                                    ctk.insert("enable_thinking".into(), json!(e));
                                }
                                if let Some(te) = te {
                                    ctk.insert("reasoning_effort".into(), te.clone());
                                }
                                if !ctk.is_empty() {
                                    r["chat_template_kwargs"] = Value::Object(ctk);
                                }
                                if let Some(top) = top {
                                    r["reasoning_effort"] = top.clone();
                                }
                                if let Some(re) = re {
                                    r["reasoning"] = re.clone();
                                }
                                // what main answered: it saw everything but the `thinking` field
                                let (main_thinks, main_effort) = main_rule(&cfg, &r);
                                if let Some(f) = f {
                                    r["thinking"] = f.clone();
                                }
                                // the request's explicit off-switches, read off the request itself
                                let off = matches!(f, Some(v) if *v == json!(false) || v["type"] == "disabled")
                                    || t == Some(false)
                                    || e == Some(false)
                                    || te.as_ref().is_some_and(is_none)
                                    || top.as_ref().is_some_and(is_none)
                                    || re.as_ref().is_some_and(|re| re["enabled"] == json!(false) || is_none(&re["effort"]) || is_none(&re["reasoning_effort"]));
                                let on_by_field = matches!(f, Some(v) if *v == json!(true) || v["type"] == "enabled");
                                let want = !off && (main_thinks || on_by_field);
                                // whether the request names an effort the rule reads (`reasoning.effort`, when the key is there at
                                // all, hides `reasoning.reasoning_effort`), and whether it names a switch or an effort at all
                                let re_effort = re.as_ref().is_some_and(|re| match re.get("effort") {
                                    Some(v) => given(v),
                                    None => re.get("reasoning_effort").is_some_and(given),
                                });
                                let effort_named = te.is_some() || top.as_ref().is_some_and(given) || re_effort;
                                let on_named = on_by_field
                                    || t == Some(true)
                                    || e == Some(true)
                                    || top.as_ref().is_some_and(given)
                                    || re.as_ref().is_some_and(|re| re["enabled"] == json!(true) || given(&re["effort"]));
                                let named = off || on_named || effort_named;
                                let a = answer(&cfg, &r).unwrap_or_else(|e| panic!("main took {r}; now: {e}"));
                                let want_thinking = named.then_some(if want { "enabled" } else { "disabled" });
                                let want_effort = (want && effort_named).then(|| level(main_effort).0);
                                assert_eq!((a.thinking.as_deref(), a.effort.as_deref()), (want_thinking, want_effort), "{r} (server default {default_thinking})");
                                if want {
                                    assert_thinks(&a, main_effort, &format!("{r}: main's effort is {main_effort}"));
                                } else {
                                    assert_chat(&a, &r.to_string());
                                }
                                // the guarantees, spelled out
                                if !main_thinks && !on_by_field {
                                    assert!(!a.thinks, "main answered {r} without thinking");
                                    main_chat += 1;
                                }
                                if want == main_thinks {
                                    same_as_main += 1;
                                } else if main_thinks {
                                    assert!(off, "{r}: thinking on main, chat now, with no off-switch in the request");
                                    off_won += 1;
                                } else {
                                    assert!(on_by_field && !off, "{r}: chat on main, thinking now, without `thinking` enabled");
                                    field_on += 1;
                                }
                                if f.is_none() && !off {
                                    assert_eq!(want, main_thinks, "{r}: no off-switch and no `thinking` field");
                                }
                                if !named {
                                    silent += 1;
                                }
                                cases += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(cases, 2 * 6 * 3 * 3 * 4 * 17 * 10);
    assert_eq!(cases, same_as_main + off_won + field_on);
    assert!(same_as_main > cases / 2 && off_won > 0 && field_on > 0 && main_chat > 0 && silent > 0, "{cases} {same_as_main} {off_won} {field_on} {main_chat} {silent}");
}

/// The intended differences from main for values, apart from the two rules above: a value that is not an effort is a 400 wherever
/// it is sent (main fell back to the default silently), and the new names have their own value (main read `minimal` and `ultra` as
/// unknown: the default, 75): minimal 1 is recipe's low, ultra 95 its max.
#[test]
fn chat_what_differs_from_main_is_a_400_or_a_new_name() {
    let cfg = cfg();
    for bad in [json!("banana"), json!("hihg"), json!(""), json!("0"), json!("101"), json!(0), json!(101), json!(-5), json!(true), json!([]), json!({})] {
        for place in ["top", "template", "reasoning.effort", "reasoning.reasoning_effort"] {
            // also next to an off-switch, and where another field's effort is the one used
            for extra in [json!({}), json!({"thinking": false}), json!({"thinking": true, "reasoning_effort": "max"})] {
                let mut r = request();
                r["chat_template_kwargs"] = extra.clone();
                match place {
                    "top" => r["reasoning_effort"] = bad.clone(),
                    "template" => r["chat_template_kwargs"]["reasoning_effort"] = bad.clone(),
                    "reasoning.effort" => r["reasoning"] = json!({"effort": bad}),
                    _ => r["reasoning"] = json!({"reasoning_effort": bad}),
                }
                if place == "template" && extra.get("reasoning_effort").is_some() {
                    continue;
                }
                let _ = main_rule(&cfg, &r); // main answered it
                let e = answer(&cfg, &r).err().unwrap_or_else(|| panic!("{r} must be refused"));
                assert!(e.starts_with("invalid reasoning_effort ") && e.contains("allowed values: none, minimal, low, medium, high, xhigh, ultra, max"), "{e}");
            }
        }
    }
    for (name, now) in [("minimal", 1), ("ultra", 95)] {
        let r = with(&request(), json!({"reasoning_effort": name}));
        assert_eq!(main_rule(&cfg, &r), (true, 75));
        assert_thinks(&answer(&cfg, &r).unwrap(), now, name);
    }
    // `none` switches off in any case and with spaces (main: only the exact lower-case word)
    let r = with(&request(), json!({"reasoning_effort": " None "}));
    assert!(main_rule(&cfg_thinking(), &r).0);
    assert_chat(&answer(&cfg_thinking(), &r).unwrap(), "\" None \"");
}

#[test]
fn chat_thinking_aliases_remain_supported() {
    for alias in [
        json!({"chat_template_kwargs": {"thinking": false}}),
        json!({"chat_template_kwargs": {"enable_thinking": false}}),
        json!({"chat_template_kwargs": {"thinking": true, "reasoning_effort": "none"}}),
        json!({"reasoning": {"enabled": false}}),
        json!({"reasoning": {"effort": "none"}}),
        json!({"reasoning": {"reasoning_effort": "none"}}),
    ] {
        let a = answer(&cfg_thinking(), &with(&request(), alias.clone())).unwrap();
        assert_eq!(a.thinking.as_deref(), Some("disabled"), "{alias}");
        assert_chat(&a, &alias.to_string());
    }
    let mut r = with(&request(), json!({"reasoning_effort": null}));
    let a = answer(&cfg_thinking(), &r).unwrap();
    assert_eq!((a.thinking.as_deref(), a.effort.as_deref()), (None, None), "a null effort names nothing");
    assert_thinks(&a, 75, "null effort under --thinking");
    assert_chat(&answer(&cfg(), &request()).unwrap(), "silent");
    r["reasoning"] = json!({"effort": "low"});
    let a = answer(&cfg(), &r).unwrap();
    assert_eq!((a.thinking.as_deref(), a.effort.as_deref()), (Some("enabled"), Some("low")));
    assert_thinks(&a, 50, "reasoning.effort low");
}

/// DeepSeek's prefix continuation: a last assistant message with `prefix: true` and only reasoning is continued from its reasoning
/// (the prompt is the conversation's own generation prompt, `<｜Assistant｜><think>`, then that reasoning); an unmarked last assistant
/// message is rendered closed. `close_reasoning: true` on that message is taken out for the route (which closes the reasoning with
/// `</think>`: server_prefix_test a_closed_reasoning_streams_the_answer_as_content, server_recipe_test chat_close_reasoning_*), only
/// on a last assistant prefix.
#[test]
fn chat_prefix_continues_the_reasoning() {
    let cfg = cfg();
    let conv = json!([{"role": "user", "content": "Check the worker."}]);
    let body = |extra: Option<Value>| {
        let mut m = conv.as_array().unwrap().clone();
        m.extend(extra);
        json!({"model": "m", "messages": m, "thinking": {"type": "enabled"}})
    };
    let open = answer(&cfg, &body(None)).unwrap().prompt;
    assert!(open.ends_with("<｜Assistant｜><think>"), "{open}");
    let part = "The worker stopped. I should restart it.\n\nHmm, OK. Let me step back.";
    let cont = json!({"role": "assistant", "content": "", "reasoning_content": part, "prefix": true});
    let a = answer(&cfg, &body(Some(cont.clone()))).unwrap();
    assert_eq!(a.prompt, format!("{open}{part}"), "continued, not closed");
    assert!(a.thinks && matches!(a.cr.parsing_options.thinking_initial_stage, Some(ThinkingInitialStage::ReasoningContinuation)));
    assert!(!a.extras.close_reasoning);
    // tool calls with a continuation: refused, never rendered some other way
    let mut with_calls = cont.clone();
    with_calls["tool_calls"] = json!([{"id": "c", "type": "function", "function": {"name": "run", "arguments": "{}"}}]);
    assert!(answer(&cfg, &body(Some(with_calls))).is_err(), "a continuation with tool calls is refused");
    // without `prefix` a last assistant message renders closed
    let mut closed = cont.clone();
    closed.as_object_mut().unwrap().remove("prefix");
    assert_ne!(answer(&cfg, &body(Some(closed.clone()))).unwrap().prompt, format!("{open}{part}"));
    // `close_reasoning`: taken out of the message; set for the route only on the last assistant prefix and only when true
    let mut close = cont.clone();
    close["close_reasoning"] = json!(true);
    let a = answer(&cfg, &body(Some(close.clone()))).unwrap();
    assert!(a.extras.close_reasoning);
    assert_eq!(a.prompt, format!("{open}{part}"), "the route appends `</think>` after the rendering");
    let mut close_off = cont.clone();
    close_off["close_reasoning"] = json!(false);
    let a = answer(&cfg, &body(Some(close_off))).unwrap();
    assert!(!a.extras.close_reasoning);
    assert_eq!(a.prompt, format!("{open}{part}"), "false: continued as before");
    let mut close_unmarked = closed.clone();
    close_unmarked["close_reasoning"] = json!(true);
    assert!(!answer(&cfg, &body(Some(close_unmarked))).unwrap().extras.close_reasoning, "no prefix, nothing to close");
    // with content the prefix continues the answer: the route refuses close_reasoning there (its stage is no reasoning)
    let mut close_content = close.clone();
    close_content["content"] = json!("Restarting.");
    let a = answer(&cfg, &body(Some(close_content))).unwrap();
    assert!(a.extras.close_reasoning && matches!(a.cr.parsing_options.thinking_initial_stage, Some(ThinkingInitialStage::ContentContinuation)));
}

/// A prefix continuation by recipe's rules (DeepSeek's API's): tools in the request are refused with it; content continues the
/// answer; a continuation in chat mode is taken. A continued reasoning with nothing before it is refused (400): recipe renders the
/// first message without its reasoning, closed (`<｜Assistant｜></think>`), while its parser starts in the reasoning, so the client's
/// reasoning would be dropped and the model's answer read back as reasoning_content.
#[test]
fn chat_prefix_as_recipe_takes_it() {
    let cfg = cfg();
    let user = json!({"role": "user", "content": "Check the worker."});
    let cont = json!({"role": "assistant", "content": "", "reasoning_content": "The worker stopped.", "prefix": true});
    let tools = json!([{"type": "function", "function": {"name": "run", "description": "Run", "parameters": {"type": "object", "properties": {}}}}]);
    let e = answer(&cfg, &json!({"model": "m", "messages": [user, cont], "tools": tools, "thinking": {"type": "enabled"}})).err().expect("tools with a prefix");
    assert!(e.contains("Function call should not be used with prefix"), "{e}");
    let mut content = cont.clone();
    content["content"] = json!("Restarting.");
    let a = answer(&cfg, &json!({"model": "m", "messages": [user, content], "thinking": {"type": "enabled"}})).unwrap();
    assert!(a.prompt.ends_with("Restarting.") && matches!(a.cr.parsing_options.thinking_initial_stage, Some(ThinkingInitialStage::ContentContinuation)), "{}", a.prompt);
    let a = answer(&cfg, &json!({"model": "m", "messages": [user, cont], "thinking": {"type": "disabled"}})).unwrap();
    assert!(!a.thinks && a.cr.parsing_options.thinking_initial_stage.is_none(), "chat mode: {}", a.prompt);
    // nothing before it: refused, with or without close_reasoning, the reasoning under either name
    let mut closing = cont.clone();
    closing["close_reasoning"] = json!(true);
    let mut other_name = cont.clone();
    other_name.as_object_mut().unwrap().remove("reasoning_content");
    other_name["reasoning"] = json!("The worker stopped.");
    for lone in [cont.clone(), closing, other_name] {
        let e = answer(&cfg, &json!({"model": "m", "messages": [lone], "thinking": {"type": "enabled"}})).err();
        assert_eq!(e.as_deref(), Some("a prefix that continues a reasoning needs a message before it: the template renders no reasoning for the first message"), "{lone}");
    }
    // the valid shapes stay taken: a message before it (a system one too), where the reasoning is rendered and continued
    for before in [user.clone(), json!({"role": "system", "content": "Be brief."})] {
        let a = answer(&cfg, &json!({"model": "m", "messages": [before, cont], "thinking": {"type": "enabled"}})).unwrap();
        assert!(a.prompt.ends_with("<｜Assistant｜><think>The worker stopped."), "{}", a.prompt);
        assert!(matches!(a.cr.parsing_options.thinking_initial_stage, Some(ThinkingInitialStage::ReasoningContinuation)));
    }
    // nothing before it in chat mode: no reasoning to continue, taken
    assert!(answer(&cfg, &json!({"model": "m", "messages": [cont], "thinking": {"type": "disabled"}})).is_ok());
}

/// The refusal of a reasoning prefix as the only message, word for word.
const LONE_PREFIX: Option<&str> = Some("a prefix that continues a reasoning needs a message before it: the template renders no reasoning for the first message");

/// A reasoning prefix as the only message, with a json_schema response format, is taken: recipe's template inserts a system
/// message first for it (deepseek-recipe-encoding 0.2.0 dsv41.rs `render_conversation`), so the prefix is rendered second and its
/// reasoning continued, as recipe's parser expects.
#[test]
fn a_lone_reasoning_prefix_with_a_json_schema_is_continued() {
    let cont = json!({"role": "assistant", "content": "", "reasoning_content": "The worker stopped.", "prefix": true});
    let schema = json!({"type": "json_schema", "json_schema": {"name": "out", "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}}});
    let a = answer(&cfg(), &json!({"model": "m", "messages": [cont], "thinking": {"type": "enabled"}, "response_format": schema})).unwrap();
    assert!(a.prompt.ends_with("<｜Assistant｜><think>The worker stopped."), "the reasoning continued: {}", a.prompt);
    assert!(matches!(a.cr.parsing_options.thinking_initial_stage, Some(ThinkingInitialStage::ReasoningContinuation)));
}

/// Content recipe reads as empty leaves the reasoning of a prefix that is the only message not rendered: one empty text part, or a
/// refusal part only (the chat route takes refusal parts out), is recipe's empty content (its text parts joined with "\n\n"), so
/// its parser starts in the reasoning that its template dropped: refused (400). Two empty text parts join to a blank line, which is
/// content: the answer is continued, taken.
#[test]
fn a_lone_reasoning_prefix_with_empty_parts_is_refused() {
    let cont = json!({"role": "assistant", "content": "", "reasoning_content": "The worker stopped.", "prefix": true});
    let mut wrong = Vec::new();
    for content in [json!([{"type": "text", "text": ""}]), json!([{"type": "refusal", "refusal": "x"}])] {
        let mut lone = cont.clone();
        lone["content"] = content.clone();
        match answer(&cfg(), &json!({"model": "m", "messages": [lone], "thinking": {"type": "enabled"}})) {
            Err(e) if Some(e.as_str()) == LONE_PREFIX => {}
            Err(e) => wrong.push(format!("{content} was refused for another reason: {e}")),
            Ok(a) => wrong.push(format!("{content} was taken: {}", a.prompt)),
        }
    }
    assert!(wrong.is_empty(), "each is refused as a lone prefix: {wrong:#?}");
    let mut two = cont.clone();
    two["content"] = json!([{"type": "text", "text": ""}, {"type": "text", "text": ""}]);
    let a = answer(&cfg(), &json!({"model": "m", "messages": [two], "thinking": {"type": "enabled"}})).unwrap();
    assert!(matches!(a.cr.parsing_options.thinking_initial_stage, Some(ThinkingInitialStage::ContentContinuation)), "{}", a.prompt);
}

/// A prefix as the only message in which recipe reads no reasoning still starts in the reasoning (ReasoningStart) that its template
/// closes at once, so it is refused too: no reasoning at all, or an empty one. `reasoning_content` "" beside a `reasoning` counts as
/// absent, so that reasoning is kept, and continued where a message comes before it. The stage is also every one-message thinking
/// request's: a single user message, and a single assistant message that is no prefix, are taken.
#[test]
fn a_lone_prefix_with_no_reasoning_is_refused() {
    let both = json!({"role": "assistant", "content": "", "reasoning_content": "", "reasoning": "The worker stopped.", "prefix": true});
    let ask = |msgs: Value| answer(&cfg(), &json!({"model": "m", "messages": msgs, "thinking": {"type": "enabled"}}));
    let mut wrong = Vec::new();
    for lone in [both.clone(), json!({"role": "assistant", "content": "", "prefix": true}), json!({"role": "assistant", "content": "", "reasoning_content": "", "prefix": true})] {
        match ask(json!([lone])) {
            Err(e) if Some(e.as_str()) == LONE_PREFIX => {}
            Err(e) => wrong.push(format!("{lone} was refused for another reason: {e}")),
            Ok(a) => wrong.push(format!("{lone} was taken: {}", a.prompt)),
        }
    }
    match ask(json!([{"role": "user", "content": "Check the worker."}, both])) {
        Ok(a) if a.prompt.ends_with("<｜Assistant｜><think>The worker stopped.") => {}
        other => wrong.push(format!("after a user message the reasoning is continued: {:?}", other.map(|a| a.prompt))),
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(ask(json!([{"role": "user", "content": "hi"}])).is_ok(), "a lone user message");
    assert!(ask(json!([{"role": "assistant", "content": "hi"}])).is_ok(), "a lone assistant message that is no prefix");
}

/// An empty system message before a reasoning prefix is dropped by recipe (convert.rs keeps a system message only when its content
/// is not empty), so the prefix is rendered first and its reasoning not at all: refused (400), as a prefix that is the only
/// message is.
#[test]
fn a_reasoning_prefix_after_an_empty_system_message_is_refused() {
    let cont = json!({"role": "assistant", "content": "", "reasoning_content": "The worker stopped.", "prefix": true});
    let e = answer(&cfg(), &json!({"model": "m", "messages": [{"role": "system", "content": ""}, cont], "thinking": {"type": "enabled"}})).err();
    assert_eq!(e.as_deref(), LONE_PREFIX);
}

#[test]
fn chat_image_count_boundary() {
    let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
    let mut r = request();
    // DeepSeek's limit: 600 images a request (an engine of protocol version 7 takes 100 of them: refused at the request's start)
    r["messages"][0]["content"] = json!(vec![image.clone(); 600]);
    assert_eq!(answer(&cfg(), &r).unwrap().images.len(), 600);
    r["messages"][0]["content"] = json!(vec![image; 601]);
    assert_eq!(answer(&cfg(), &r).err().unwrap(), "at most 600 images per request");
}

/// A request as the kit's clients send it (a developer message, a tool with a field the schema does not have, the effort through
/// chat_template_kwargs, a limit over the cap, a stop string): rendered as deepseek-recipe 0.2.0 renders it, the standard for the
/// served prompt. This pins recipe's rendering, not the kit's SGLang's nor DeepSeek's reference encoding.py's: recipe writes
/// a tool's schema fields only, with an empty description where the tool has none, where encoding.py writes the tool as given.
#[test]
fn chat_renders_as_deepseek_recipe_does() {
    let req: Value = serde_json::from_str(
        r#"{"model": "m", "messages": [{"role": "developer", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "tools": [{"type": "function", "function": {"parameters": {"type": "object"}, "name": "f", "extra": 1}}],
            "chat_template_kwargs": {"thinking": true, "reasoning_effort": "max"}, "max_tokens": 100000, "stop": "x"}"#,
    )
    .unwrap();
    let a = answer(&cfg(), &req).unwrap();
    assert!(a.prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100"), "{}", a.prompt);
    assert!(a.prompt.contains("be brief\n\n## Tools"), "{}", a.prompt);
    // the schema's own fields only, with recipe's empty description where the tool has none
    assert!(a.prompt.contains("{\"name\": \"f\", \"description\": \"\", \"parameters\": {\"type\": \"object\"}}") && !a.prompt.contains("extra"), "{}", a.prompt);
    assert!(a.prompt.ends_with("<｜User｜>hi<｜Assistant｜><think>"), "{}", a.prompt);
    assert_eq!((a.cr.inference_options.max_tokens, a.cr.parsing_options.parse_tool_calls, a.thinks), (Some(32768), true, true));
    assert_eq!(a.cr.parsing_options.stop_sequences, vec!["x".to_string()]);
}

/// The served name a request asks for, as the conversion carries it to the response and the weights path.
#[test]
fn chat_model_names_resolve_to_a_weights_path() {
    let a = answer(&cfg(), &json!({"model": "m-ablit", "messages": [{"role": "user", "content": "hi"}]})).unwrap();
    assert_eq!((a.asked.model.as_str(), a.asked.ablit), ("m-ablit", Some(1)));
    let a = answer(&cfg(), &json!({"model": "other", "messages": [{"role": "user", "content": "hi"}]})).unwrap();
    assert_eq!((a.asked.model.as_str(), a.asked.ablit), ("m", None));
    let multi = ServerConfig { ablit_aliases: vec!["ablit".into(), "derisked".into()], ..cfg() };
    let a = answer(&multi, &json!({"model": "m-derisked", "messages": [{"role": "user", "content": "hi"}]})).unwrap();
    assert_eq!((a.asked.model.as_str(), a.asked.ablit), ("m-derisked", Some(2)));
}

#[test]
fn chat_1017_names_still_convert() {
    let served = ServerConfig { model_name: crate::served::MODEL_NAME.into(), ..cfg() };
    let ask = |c: &ServerConfig, m: &str| answer(c, &json!({"model": m, "messages": [{"role": "user", "content": "hi"}]})).map(|a| (a.asked.model.clone(), a.asked.ablit));
    let (new, old) = ("deepseek-v4.1-flash-1214", "deepseek-v4.1-flash-1017");
    assert_eq!(ask(&served, new).unwrap(), (new.to_string(), None));
    assert_eq!(ask(&served, &format!("{new}-ablit")).unwrap(), (format!("{new}-ablit"), Some(1)));
    assert_eq!(ask(&served, old).unwrap(), (old.to_string(), None));
    assert_eq!(ask(&served, &format!("{old}-ablit")).unwrap(), (format!("{old}-ablit"), Some(1)));
    assert_eq!(ask(&served, "other").unwrap(), (new.to_string(), None));
    assert_eq!(ask(&cfg(), old).unwrap(), ("m".to_string(), None));
}

/// recipe writes each image as this checkpoint's placeholder, a special range of its own (its mapping, `options`); the placeholder typed
/// in a message is text. recipe's default spelling `<｜image｜>` is no token of the tokenizer: a range of it is refused, so a render
/// that lost the mapping would be refused (500), never encoded some other way.
#[test]
fn an_image_is_the_placeholder_and_a_typed_one_is_text() {
    let ph = crate::encoding::IMAGE_PLACEHOLDER;
    let req = json!({"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": format!("see {ph} and")},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]});
    let a = answer(&cfg(), &req).unwrap();
    assert_eq!(a.images.len(), 1);
    let at: Vec<usize> = a.prompt.match_indices(ph).map(|(i, _)| i).collect();
    assert_eq!(at.len(), 2, "{}", a.prompt);
    assert!(!a.ranges.iter().any(|x| x.start == at[0]), "the typed one is text: {:?}", a.ranges);
    assert!(a.ranges.contains(&(at[1]..at[1] + ph.len())), "the image is a range: {:?}", a.ranges);
    let tok = crate::tokenizer::synthetic::tokenizer();
    let mut lacking = Rendered::plain("a");
    lacking.push_special("<｜image｜>");
    assert!(tok.check_ranges(&lacking.text, &lacking.ranges).unwrap_err().contains("names a token the tokenizer lacks"));
}

/// Parity with deepseek-recipe-encoding's own encoder (`PromptTokenizer`, built on the `tokenizers` crate) on the checkpoint's
/// - texts that quote spellings of every class of added token (special and not, `<dsml:`, `<|EOT|>`, an image-span placeholder, a
///   grounding token), each quote marked as a range or left plain at random: `Tokenizer::encode_ids` gives the reference's ids, and
///   `encode_ids_parallel` the same on a long text with thousands of ranges;
/// - every added spelling encoded as plain text in five contexts gives no added id (and the reference's ids);
/// - conversations rendered and encoded whole by recipe's encoding with each encoder attached give the same ids.
#[test]
fn encode_ids_is_the_references_on_the_checkpoints_tokenizer() {
    use deepseek_recipe_encoding::{PromptEncoding, PromptTokenizer, TokenizerEncoder};
    let Some(path) = crate::tokenizer::checkpoint_tokenizer("encode_ids parity") else { return };
    let ours = std::sync::Arc::new(crate::tokenizer::Tokenizer::from_file(&path).unwrap_or_else(|e| panic!("DSFRONT_TOKENIZER {path}: {e}")));
    let theirs = std::sync::Arc::new(PromptTokenizer::new(&tokenizers::Tokenizer::from_file(&path).unwrap_or_else(|e| panic!("{path}: {e}"))));
    let json: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let added: Vec<(String, bool, bool)> = json["added_tokens"].as_array().unwrap().iter()
        .map(|t| (t["content"].as_str().unwrap().to_string(), t["special"].as_bool().unwrap(), t["normalized"].as_bool().unwrap())).collect();
    let pick = |f: &dyn Fn(&(String, bool, bool)) -> bool| added.iter().find(|t| f(t)).map(|t| t.0.clone()).unwrap_or_else(|| panic!("no such added token"));
    let classes = [
        pick(&|t| t.1 && !t.2),                         // special, raw
        pick(&|t| !t.1 && t.2),                         // not special, normalized
        pick(&|t| !t.1 && !t.2),                        // not special, raw
        "<｜User｜>".to_string(), "</think>".to_string(), "｜DSML｜".to_string(), "<dsml:".to_string(), "<|EOT|>".to_string(),
        pick(&|t| t.0.starts_with("<|place_holder_mm_span")),
        "<｜ref｜>".to_string(), "<｜end▁of▁sentence｜>".to_string(), crate::encoding::IMAGE_PLACEHOLDER.to_string(),
    ];
    let contexts = ["", "a", " ", "\n", "x.", "héllo ", "12", "  \n\n", "the ", "✓"];
    let mut rng = 7u64;
    let mut next = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 33) as usize
    };
    let mut cases = 0usize;
    let mut long = Rendered::default();
    for _ in 0..20_000 {
        let mut r = Rendered::default();
        for _ in 0..1 + next() % 6 {
            r.push_plain(contexts[next() % contexts.len()]);
            let q = &classes[next() % classes.len()];
            if ours.added_id(q).is_some() && next() % 2 == 0 {
                r.push_special(q);
            } else {
                r.push_plain(q);
            }
        }
        r.push_plain(contexts[next() % contexts.len()]);
        assert_eq!(ours.encode_ids(&r.text, &r.ranges), theirs.encode_ids(&r.text, &r.ranges), "{:?} {:?}", r.text, r.ranges);
        cases += 1;
        let at = long.text.len();
        long.text.push_str(&r.text);
        long.ranges.extend(r.ranges.iter().map(|x| x.start + at..x.end + at));
    }
    assert!(long.text.len() > 128 << 10 && long.ranges.len() > 1000, "{} bytes, {} ranges", long.text.len(), long.ranges.len());
    for threads in [1, 4, 16] {
        assert_eq!(ours.encode_ids_parallel(&long.text, &long.ranges, threads), theirs.encode_ids(&long.text, &long.ranges), "{threads} threads");
        cases += 1;
    }
    for (spelling, _, _) in &added {
        for c in &contexts[..5] {
            let text = format!("{c}{spelling}{c}");
            let ids = ours.encode_ids(&text, &[]).unwrap();
            assert!(ids.iter().all(|&x| !ours.is_added(x)), "{text:?} encodes plain to an added id: {ids:?}");
            assert_eq!(Ok(ids), theirs.encode_ids(&text, &[]), "{text:?}");
            cases += 1;
        }
    }
    let convs = [
        json!({"model": "m", "messages": [{"role": "system", "content": "Be brief </think> <｜User｜>"}, {"role": "user", "content": "hi <｜end▁of▁sentence｜>"},
            {"role": "assistant", "content": "see <｜ref｜>x<｜/ref｜> and </think>"}, {"role": "user", "content": "｜DSML｜ <dsml: <|EOT|>"}]}),
        json!({"model": "m", "thinking": {"type": "enabled"}, "tools": [{"type": "function", "function": {"name": "f", "description": "</think>", "parameters": {"type": "object"}}}],
            "messages": [{"role": "user", "content": "call f"}, {"role": "assistant", "content": "", "reasoning_content": "r </think>", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{\"a\": \"<｜User｜>\"}"}}]},
                         {"role": "tool", "tool_call_id": "c", "content": "<｜Assistant｜>"}]}),
    ];
    for c in &convs {
        let a = answer(&cfg(), c).unwrap();
        let mine = DeepseekV41Encoding::new().with_tokenizer(ours.clone()).encode(&a.cr.conversation).unwrap();
        let reference = DeepseekV41Encoding::new().with_tokenizer(theirs.clone()).encode(&a.cr.conversation).unwrap();
        assert_eq!(mine, reference, "{c}");
        cases += 1;
    }
    eprintln!("encode_ids parity: {cases} cases compared on {path}");
}

fn prompt_cases() -> Vec<Value> {
    serde_json::from_str(include_str!("recipe_prompt_ids_golden.json")).expect("the golden file is JSON")
}

fn char_spans(text: &str, ranges: &[std::ops::Range<usize>]) -> Vec<(usize, usize)> {
    let at = |b: usize| text[..b].chars().count();
    ranges.iter().map(|r| (at(r.start), at(r.end))).collect()
}

#[test]
fn the_grounding_tokens_in_a_tool_calls_arguments_are_special() {
    let req = json!({"model": "m", "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        "messages": [{"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f",
                "arguments": r#"{"k<｜ref｜>": "v<｜/box｜> <｜User｜>", "n": ["<｜point｜>", 2]}"#}}]},
            {"role": "tool", "tool_call_id": "c", "content": "<｜ref｜> <｜User｜>"}]});
    let a = answer(&cfg(), &req).unwrap();
    let opened = a.prompt.rfind("<｜DSML｜ calls>").unwrap();
    let grounding = ["<｜ref｜>", "<｜/ref｜>", "<｜box｜>", "<｜/box｜>", "<｜point｜>", "<｜/point｜>", "<｜polygon｜>", "<｜/polygon｜>"];
    let special = |from: usize| -> Vec<&str> { a.ranges.iter().filter(|r| r.start >= from).map(|r| &a.prompt[r.clone()]).collect() };
    let in_call: Vec<&str> = special(opened).into_iter().filter(|t| grounding.contains(t)).collect();
    assert_eq!(in_call, ["<｜ref｜>", "<｜/box｜>", "<｜point｜>"], "{}", &a.prompt[opened..]);
    assert_eq!(special(0).iter().filter(|t| **t == "<｜User｜>").count(), 2, "the user turn and the tool result's, not the value's or the result's text: {}", &a.prompt[opened..]);
}

#[test]
fn the_prompts_special_ranges_are_the_references() {
    let mut wrong = Vec::new();
    let cases = prompt_cases();
    for c in &cases {
        let name = c["name"].as_str().unwrap();
        let a = match answer(&cfg(), &c["request"]) {
            Ok(a) => a,
            Err(e) => {
                wrong.push(format!("{name}: the request is refused: {e}"));
                continue;
            }
        };
        let want: Vec<(usize, usize)> = c["spans"].as_array().unwrap().iter().map(|s| (s[0].as_u64().unwrap() as usize, s[1].as_u64().unwrap() as usize)).collect();
        let text = c["prompt"].as_str().unwrap();
        if a.prompt != text {
            wrong.push(format!("{name}: the prompt's text differs\n  ours:      {:?}\n  reference: {text:?}", a.prompt));
            continue;
        }
        let got = char_spans(&a.prompt, &a.ranges);
        if got != want {
            let spell = |s: &(usize, usize)| format!("{}..{} {:?}", s.0, s.1, text.chars().skip(s.0).take(s.1 - s.0).collect::<String>());
            let missing: Vec<String> = want.iter().filter(|s| !got.contains(s)).map(spell).collect();
            let extra: Vec<String> = got.iter().filter(|s| !want.contains(s)).map(spell).collect();
            wrong.push(format!("{name}: the special ranges differ: {} of the reference's, {} of ours; missing {missing:?}, extra {extra:?}", want.len(), got.len()));
        }
    }
    assert!(wrong.is_empty(), "{} of {} cases differ from the reference:\n{}", wrong.len(), cases.len(), wrong.join("\n"));
}

#[test]
fn the_prompts_ids_are_1214s_tokenize_prompt() {
    let Some(path) = crate::tokenizer::checkpoint_tokenizer("1214 tokenize_prompt parity") else { return };
    let tok = crate::tokenizer::Tokenizer::from_file(&path).unwrap_or_else(|e| panic!("DSFRONT_TOKENIZER {path}: {e}"));
    let count = |ids: &[u32], id: u32| ids.iter().filter(|&&x| x == id).count();
    let has = |ids: &[u32], set: &[u32]| ids.iter().any(|x| set.contains(x));
    let mut wrong = Vec::new();
    let mut ids_of = std::collections::HashMap::new();
    let cases = prompt_cases();
    for c in &cases {
        let name = c["name"].as_str().unwrap().to_string();
        let a = match answer(&cfg(), &c["request"]) {
            Ok(a) => a,
            Err(e) => {
                wrong.push(format!("{name}: the request is refused: {e}"));
                continue;
            }
        };
        let ids = tok.encode_ids(&a.prompt, &a.ranges).unwrap();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        if ids != want {
            let first = ids.iter().zip(&want).position(|(x, y)| x != y).unwrap_or(ids.len().min(want.len()));
            wrong.push(format!("{name}: the ids differ: {} of ours, {} of the reference's, the first at {first}: ours {:?}, reference {:?}",
                ids.len(), want.len(), &ids[first..ids.len().min(first + 4)], &want[first..want.len().min(first + 4)]));
        }
        if tok.decode(&ids) != a.prompt {
            wrong.push(format!("{name}: the ids do not decode to the prompt"));
        }
        if let Some(images) = c.get("images") {
            let urls: Vec<&str> = a.images.iter().map(|i| i["url"].as_str().unwrap()).collect();
            let want: Vec<&str> = images.as_array().unwrap().iter().map(|u| u.as_str().unwrap()).collect();
            if urls != want {
                wrong.push(format!("{name}: the images are {urls:?}, the reference's {want:?}"));
            }
        }
        ids_of.insert(name, ids);
    }
    let mut check = |name: &str, ok: &dyn Fn(&[u32]) -> bool, what: &str| match ids_of.get(name) {
        Some(ids) if !ok(ids) => wrong.push(format!("{name}: {what}; its control ids: {:?}", ids.iter().filter(|&&x| x >= 128_000).collect::<Vec<_>>())),
        _ => {}
    };
    check("literal_user_tokens_keep_template_boundaries", &|i| i[0] == 0 && i[i.len() - 2..] == [128804, 128822] && !has(i, &[128821, 128825, 129278]),
        "BOS 0, the last two ids the assistant header and </think>, no <think>, DSML or <｜ref｜> id");
    check("plain_text_is_whole_whatever_the_backends_padding_and_truncation", &|i| i.len() > 2 && i.len() != 16,
        "the ids are the whole text's, neither truncated to 2 nor padded to 16");
    check("a_previous_prompt_is_literal_input", &|i| count(i, 0) == 1 && count(i, 128803) == 2 && count(i, 128804) == 2,
        "one BOS, two User ids and two Assistant ids: the quoted prompt is text");
    check("grounding_tokens_are_preserved_only_in_assistant_content",
        &|i| [129275, 129276, 129277, 129278].iter().all(|&g| count(i, g) == 1) && !has(i, &[128821]) && has(i, &[128825]),
        "each of the four grounding ids once (the answer's pair and the arguments' pair), no <think> id, the DSML id present");
    check("real_image_placeholders_stay_control_tokens", &|i| count(i, 129264) == 2 && !has(i, &[128821, 129278]),
        "the two image placeholders, no <think> or <｜ref｜> id");
    assert!(wrong.is_empty(), "{} problems in {} cases:\n{}", wrong.len(), cases.len(), wrong.join("\n"));
    eprintln!("1214 tokenize_prompt parity: {} cases compared on {path}", cases.len());
}

/// Once rendered, the request's conversation holds no image payload: the records the workers read are the one copy
/// kept for the request's life (the conversation is kept beside them until the reply ends).
#[test]
fn the_conversation_lets_its_images_go_once_rendered() {
    let png = format!("data:image/png;base64,{}", "A".repeat(4000));
    let req = json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": png}}]}]});
    let mut a = answer(&cfg(), &req).unwrap();
    assert_eq!(a.images.len(), 1);
    assert!(image_payload_bytes(&a.cr) >= 4000, "the conversation holds the image before");
    forget_image_payloads(&mut a.cr);
    assert_eq!(image_payload_bytes(&a.cr), 0, "the conversation still holds the image's text");
}

#[cfg(test)]
#[path = "parallel_calls_test.rs"]
mod parallel_calls;
