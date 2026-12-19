use dsfront::tokenizer::Tokenizer;
use std::io::BufRead;
use std::time::Instant;

/// The tokenizer a command reads without --tokenizer: the checkpoint's, in the model folder deploy/setup.sh makes (~/dsgb10/model).
const DEFAULT_TOKENIZER: &str = "~/dsgb10/model/tokenizer.json";

/// DEFAULT_TOKENIZER with its leading ~/ as $HOME (as it stands when HOME is unset).
fn default_tokenizer() -> String {
    match std::env::var("HOME") {
        Ok(home) if !home.is_empty() => format!("{home}/{}", &DEFAULT_TOKENIZER[2..]),
        _ => DEFAULT_TOKENIZER.to_string(),
    }
}

fn usage() -> ! {
    eprintln!(
        "usage:
  dsfront serve [options]                             the OpenAI-compatible server
      --listen ADDR             127.0.0.1:18890; repeat it for more (loopback or specific addresses;
                                never 0.0.0.0 or ::)
      --engine-socket PATH      /tmp/dsgb10-engine.sock
      --api-key-file PATH       require this bearer key (the file's content, trimmed)
      --model-name NAME         deepseek-v4.1-flash-1214; also served as NAME-ablit, which runs a
                                request on the ablated weights path (NAME and any other `model` run on
                                the plain path). On the default name the 1017 engine's two names,
                                deepseek-v4.1-flash-1017 and deepseek-v4.1-flash-1017-ablit, are still
                                answered as they were (the same two paths, the reply under the name sent)
      --ablit-alias SUFFIX      serve NAME-SUFFIX on the next --ablit slot (repeatable, up to 4;
                                default: `ablit` unless --no-ablit-alias)
      --no-ablit-alias          serve NAME only
      --max-tokens N            default and cap for max_tokens: 1048576
      --thinking                thinking on when a request does not say (the default)
      --no-thinking             thinking off when a request does not say (the later
                                of --thinking and --no-thinking wins); requests can override it
      --temperature T --top-p P sampling defaults for a request that names none: 1.0 and 1.0 (temperature
                                0 to 2, top_p above 0 and at most 1). DeepSeek's rules apply to them as to a
                                request's: with thinking on the temperature is 1.0 and top_p at least 0.95;
                                with thinking off top_p is 1.0
      --no-loop-guard           do not stop repetition loops
      --loop-repair on|off      when the guard sees a loop in the reasoning, end the reasoning there and let the model answer in
                                the same reply, and cut looped spans out of earlier turns' reasoning (default on; the dashboard's
                                LOOP REPAIR switch changes it live and keeps the choice in front-settings.json beside --table-file)
      --dump-dir DIR            write each request, prompt and ids to DIR, and at its end the output's
                                ids (N.out.json; debugging and bench traces)
      --hold-s N                while the engine is down (the ring lent, or a restart), a request
                                waits this long (900), then is answered 503 with Retry-After: 60
      --admin-socket PATH       commands from service.sh (mode 600): status, hold IDLE_S, release
      --table-file PATH         the session table, saved here while serving and at a stop, and taken back
                                at the next start (mode 600, in a directory of mode 700; it holds hashes and
                                numbers, never a conversation's text), so that the engine's kept sessions are
                                found again
      --no-prefix               say protocol version 4 to the engine: every request carries its whole prompt
                                (the engine's own frames before a request could carry only its suffix)
      --table-save-s N          while serving, save the table every N seconds when it has changed
                                (30; 0 = only at the stop); written whole or not at all, off the
                                request path
      --table-days N            sessions unused for longer are not kept: 7
      --front-table-mib N       the most memory the session table may hold, counted by what its buffers allocate:
                                0 = from --front-mib (the cap / 1.1, less 107; the default),
                                or no limit when --front-mib is 0; the oldest idle sessions go first, beside the
                                engine's position limit
      --front-mib N             the most memory this process may hold as the kernel counts it, read every 10 s:
                                840 by default, the same number as the engine's --front-mib; 0 = not watched; over it, idle sessions go, oldest first (not
                                below half of what the table held when it went over, and not at all while the
                                memory does not fall as they go); image requests are never refused for it
      --node-stats HOST:PORT,... each rank's sampler, in rank order (docs/dashboard.md): the dashboard at
                                /dashboard polls them while it is open; without them its NODE HEALTH is empty
      --dashboard-host NAME     a host name the dashboard also answers (repeat it), e.g. a proxy's; it always
                                answers localhost and the listen addresses, and refuses every other Host
      --fan-tool PATH           the fan tool (dgx-fan-fleet, docs/dashboard.md): the dashboard then has a COOLING AND CLOCK box
                                that sets the Sparks' fan profile and GPU clock limit; without it the box is absent
      --vision-addr HOST:PORT   with --vision container: the image encoder (tools/vision) that turns images into
                                embedding rows (docs/vision.md); without it, under that flag, images are refused
      --vision engine|container where images are encoded: container (the rollback) asks the encoder at --vision-addr for
                                embedding rows and sends them in the request; engine asks the media workers at --media-addr
                                for each image's padded pixels, and the engine encodes them: an engine of protocol version 8
                                pulls each image as it reaches it (DeepSeek's limits: 600 images a request, 8192 pixels a side
                                or 4096 at 15 images or more, 32 MiB an image, 64 MiB of images a request, the engine's own
                                image rows), an older one gets them all in the request (100 images) (docs/vision.md)
      --media-addr HOST:PORT[,HOST:PORT...]
                                the media workers (tools/vision/media_worker.py, one on each Spark), which read and pad
                                the images and decode video, and hold no model; each image's calls go to the least busy one,
                                and one that does not answer is skipped; the first takes a whole request's images and video;
                                required with an explicit --vision engine; without --media-addr images are refused
      --max-body-mb N           the largest request body taken, in MiB: 48 (DeepSeek's); a larger one is
                                answered 413. Raise it for requests that carry many large images or video
                                inline; a body costs several times its size in memory while its
                                request is prepared (docs/vision.md)
      --body-idle-s N           with image leases (protocol 9), how long any request body may send nothing: 30;
                                past it the request is answered 408 (its lease, if any, closes)
      --body-min-kib-s N        with image leases, the least any request body must send a second, measured over
                                each --body-idle-s (a wait for a lease's grant not counted): 16 (0: no minimum);
                                under it, 408 (its lease, if any, closes)
      --max-image-rows N        the whole-frame paths only (an engine of protocol version 7, or --vision
                                container): the most image tokens (embedding rows) the images of one request
                                sent whole may take together: 40000; more is answered 400 (docs/vision.md); at
                                most 110000. Not the engine's --max-image-rows (the rows a pulled request may
                                take there, which a version-8 engine says in its CAPS; the front-end keeps none)
      --max-image-rows-in-flight N
                                the whole-frame paths only: the most image tokens their requests being answered
                                may hold together: 80000 (two full requests). One that does not fit waits for
                                room, first come first served; pulled requests and text are never counted. Not
                                below --max-image-rows
  dsfront admin --socket PATH <command>               one command to a server's admin socket; prints
                                                      the answer (docs/engine.md, \"Launch and stop\")
  dsfront mock-engine [options]                       a rank-0 stand-in (docs/protocol.md)
      --socket PATH             /tmp/dsgb10-engine.sock
      --delay-ms N              per generated token: 5
      --prefill-tps N           simulated prefill tokens/s: 20000
      --mock-version N          the newest protocol version it speaks (4 to 9): 7
      --max-context N           1048576
  dsfront mock-node-stats --port P --rank R           a rank's sampler stand-in on 127.0.0.1:P (docs/dashboard.md)
  dsfront tokcheck <cases.jsonl>                      compare against reference ids ({{\"text\",\"ids\"}} per line)
  dsfront enccheck <cases.jsonl> [--encoding E]       compare the chat encoding with encoding.py's (tools/gen_encoding_cases.py)
  dsfront tokenize <file>                             print ids of a file's text
  dsfront tokbench <file>                             tokenisation throughput (a --dump-dir record: its prompt and special ranges)
  every command that tokenises takes --tokenizer PATH ({DEFAULT_TOKENIZER})"
    );
    std::process::exit(2)
}

fn parse_opt<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    match opt(args, name) {
        None => default,
        Some(v) => v.parse().unwrap_or_else(|_| {
            eprintln!("bad value for {name}: {v}");
            std::process::exit(2)
        }),
    }
}

/// enccheck's `--encoding` option, else `default` (v4.1, the encoding its case files without a flag are made with).
fn encoding_opt(args: &[String], default: dsfront::encoding::Encoding) -> dsfront::encoding::Encoding {
    opt(args, "--encoding").map_or(default, |v| {
        dsfront::encoding::Encoding::parse(&v).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2)
        })
    })
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread().enable_all().build().expect("tokio runtime")
}

/// Options `serve` took once and reads no more: every route renders through deepseek-recipe, which applies its own effort rules
/// and renders the served checkpoint's format. Given, the option and its value are left unread, with one warning line at the start,
/// so a pico.env that still passes them starts the front end.
const RETIRED_SERVE_OPTIONS: [(&str, &str); 2] = [
    ("--effort", "--effort is no longer used: a request with no effort gets deepseek-recipe's default (75)"),
    ("--encoding", "--encoding is no longer used: deepseek-recipe renders V4.1-1017"),
];

/// The warning line of each retired option `args` gives, in the table's order.
fn retired_option_warnings(args: &[String]) -> Vec<&'static str> {
    RETIRED_SERVE_OPTIONS.iter().filter(|(o, _)| args.iter().any(|a| a == o)).map(|(_, w)| *w).collect()
}

fn serve(args: &[String]) {
    use dsfront::server::{router, App, ServerConfig};
    for w in retired_option_warnings(args) {
        eprintln!("warning: {w}");
    }
    let mut listen: Vec<std::net::SocketAddr> = opts(args, "--listen")
        .iter()
        .map(|v| {
            v.parse().unwrap_or_else(|_| {
                eprintln!("bad value for --listen: {v}");
                std::process::exit(2)
            })
        })
        .collect();
    if listen.is_empty() {
        listen.push("127.0.0.1:18890".parse().unwrap());
    }
    for a in &listen {
        if unspecified(a.ip()) {
            eprintln!("refusing to listen on {a}: bind to loopback or specific addresses");
            std::process::exit(2);
        }
    }
    let api_key = opt(args, "--api-key-file").map(|p| {
        let k = std::fs::read_to_string(&p).unwrap_or_else(|e| {
            eprintln!("{p}: {e}");
            std::process::exit(1)
        });
        let k = k.trim().to_string();
        if k.is_empty() {
            eprintln!("{p} is empty");
            std::process::exit(1);
        }
        k
    });
    if api_key.is_none() {
        eprintln!("warning: no --api-key-file, requests are not authenticated");
    }
    let vision = vision_opt(args).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });
    let mut dashboard_hosts: Vec<String> = vec!["localhost".into()];
    dashboard_hosts.extend(listen.iter().map(|a| a.ip().to_string()));
    dashboard_hosts.extend(opts(args, "--dashboard-host").into_iter().map(|h| h.to_ascii_lowercase()));
    let no_ablit = args.iter().any(|a| a == "--no-ablit-alias");
    let ablit_aliases = opts(args, "--ablit-alias");
    if no_ablit && !ablit_aliases.is_empty() {
        eprintln!("cannot pass both --no-ablit-alias and --ablit-alias");
        std::process::exit(2);
    }
    if ablit_aliases.len() > 4 {
        eprintln!("at most 4 --ablit-alias flags are supported");
        std::process::exit(2);
    }
    if ablit_aliases.iter().any(|s| s.is_empty()) {
        eprintln!("--ablit-alias requires a non-empty suffix");
        std::process::exit(2);
    }
    let mut cfg = ServerConfig {
        dashboard_hosts,
        model_name: opt(args, "--model-name").unwrap_or_else(|| dsfront::served::MODEL_NAME.into()),
        ablit_alias: !no_ablit,
        ablit_aliases,
        api_key,
        max_tokens_cap: parse_opt(args, "--max-tokens", dsfront::served::MAX_TOKENS),
        default_thinking: dsfront::served::default_thinking(args),
        default_temperature: parse_opt(args, "--temperature", dsfront::served::TEMPERATURE),
        default_top_p: parse_opt(args, "--top-p", dsfront::served::TOP_P),
        loop_guard: if args.iter().any(|a| a == "--no-loop-guard") { None } else { Some(Default::default()) },
        loop_repair: opt(args, "--loop-repair").map_or(true, |v| v != "off"),
        loop_repair_file: opt(args, "--table-file").map(|t| std::path::PathBuf::from(t).with_file_name("front-settings.json")),
        tokenize_threads: parse_opt(args, "--tokenize-threads", 8usize).max(1),
        dump_dir: opt(args, "--dump-dir").map(Into::into),
        hold: std::time::Duration::from_secs(parse_opt(args, "--hold-s", dsfront::served::HOLD_S)),
        vision_addr: opt(args, "--vision-addr"),
        vision,
        media_addr: opt(args, "--media-addr"),
        max_image_rows: max_image_rows(args),
        max_body_bytes: max_body_bytes(args),
        body_idle: std::time::Duration::from_secs(parse_opt(args, "--body-idle-s", dsfront::server::BODY_IDLE_S).max(1)),
        body_min_rate: parse_opt(args, "--body-min-kib-s", dsfront::server::BODY_MIN_KIB_S) << 10,
        max_image_rows_in_flight: max_image_rows_in_flight(args),
        fan_tool: opt(args, "--fan-tool").map(Into::into),
        front_table_mib: parse_opt(args, "--front-table-mib", dsfront::server::DEFAULT_FRONT_TABLE_MIB),
        front_mib: parse_opt(args, "--front-mib", dsfront::served::FRONT_MIB),
    };
    if let Err(e) = dsfront::served::check_sampling(cfg.default_temperature, cfg.default_top_p) {
        eprintln!("{e}");
        std::process::exit(2);
    }
    // the one memory cap bounds the table too, unless the table's own bound is given
    if cfg.front_table_mib == 0 {
        cfg.front_table_mib = dsfront::server::table_mib_from_front(cfg.front_mib);
    }
    let node_stats: Vec<String> = opt(args, "--node-stats").map_or(Vec::new(), |v| v.split(',').map(|a| a.trim().to_string()).filter(|a| !a.is_empty()).collect());
    let admin = opt(args, "--admin-socket");
    let table = opt(args, "--table-file").map(std::path::PathBuf::from);
    let table_age_s = (parse_opt(args, "--table-days", 7f64) * 86400.0) as u64;
    let table_save_s = parse_opt(args, "--table-save-s", 30u64);
    dsfront::session::cap_heap_arenas(2);
    let tok = std::sync::Arc::new(load_tokenizer(args));
    let socket = opt(args, "--engine-socket").unwrap_or_else(|| dsfront::protocol::DEFAULT_SOCKET.into());
    let prefix = !args.iter().any(|a| a == "--no-prefix");
    let _claim = dsfront::engine::claim_socket(std::path::Path::new(&socket)).unwrap_or_else(|e| {
        eprintln!("dsfront: {e}");
        std::process::exit(2);
    });
    runtime().block_on(async move {
        let engine = dsfront::engine::EngineClient::start_with(socket.into(), prefix);
        let app = App::new(cfg, tok, engine);
        dsfront::dashboard::spawn(app.clone(), node_stats);
        if let Some(t) = &table {
            eprintln!("{}", app.load_sessions(t, table_age_s));
        }
        let saver = app.clone();
        if let Some(t) = &table {
            app.spawn_table_saver(t.clone(), table_age_s, std::time::Duration::from_secs(table_save_s));
        }
        app.spawn_front_governor(dsfront::server::FRONT_WATCH_EVERY);
        app.spawn_front_status(std::time::Duration::from_secs(60));
        if let Some(path) = admin {
            let (gate, engine) = (app.gate.clone(), app.engine.clone());
            tokio::spawn(async move {
                if let Err(e) = dsfront::gate::admin(gate, engine, path.clone().into()).await {
                    eprintln!("admin socket {path}: {e}");
                    std::process::exit(1);
                }
            });
        }
        // every address bound before any is served: one that cannot be bound stops the start
        let mut listeners = Vec::new();
        for a in &listen {
            listeners.push(tokio::net::TcpListener::bind(a).await.unwrap_or_else(|e| {
                eprintln!("cannot listen on {a}: {e}");
                std::process::exit(1)
            }));
        }
        let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
        let gate = app.gate.clone();
        tokio::spawn(async move {
            let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("signal");
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
            eprintln!("shutting down");
            gate.close(); // requests waiting at the gate are answered now, not at the hold limit
            let _ = stop_tx.send(true);
        });
        let routes = router(app);
        let mut servers = tokio::task::JoinSet::new();
        for (a, l) in listen.iter().zip(listeners) {
            eprintln!("serving on http://{a}/v1");
            let mut stop = stop_rx.clone();
            let shutdown = async move {
                let _ = stop.wait_for(|s| *s).await;
            };
            servers.spawn(std::future::IntoFuture::into_future(axum::serve(dsfront::linger::LingerListener::new(l), routes.clone().into_make_service_with_connect_info::<dsfront::linger::Peer>()).with_graceful_shutdown(shutdown)));
        }
        while let Some(r) = servers.join_next().await {
            r.expect("server task").expect("server");
        }
        if let Some(t) = &table {
            eprintln!("{}", saver.save_sessions(t, table_age_s));
        }
    });
}

/// 0.0.0.0, ::, and :: with 0.0.0.0 mapped into it: every address of the box
fn unspecified(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => v4.is_unspecified(),
        std::net::IpAddr::V6(v6) => v6.is_unspecified() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_unspecified()),
    }
}

/// One command to a server's admin socket (gate.rs); prints the one-line answer. Exit 2 when there
/// is no answer.
fn admin(args: &[String]) {
    use std::io::{Read, Write};
    let sock = opt(args, "--socket").unwrap_or_else(|| usage());
    let mut words = Vec::new();
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--socket" {
            i += 2;
            continue;
        }
        words.push(args[i].as_str());
        i += 1;
    }
    if words.is_empty() {
        usage();
    }
    let fail = |e: std::io::Error| -> ! {
        eprintln!("{sock}: {e}");
        std::process::exit(2)
    };
    let mut s = std::os::unix::net::UnixStream::connect(&sock).unwrap_or_else(|e| fail(e));
    s.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap_or_else(|e| fail(e));
    writeln!(s, "{}", words.join(" ")).unwrap_or_else(|e| fail(e));
    let mut reply = String::new();
    s.read_to_string(&mut reply).unwrap_or_else(|e| fail(e));
    if reply.trim().is_empty() {
        eprintln!("{sock}: no answer");
        std::process::exit(2);
    }
    print!("{reply}");
}

fn mock_engine(args: &[String]) {
    let cfg = dsfront::mock::MockConfig {
        socket: opt(args, "--socket").unwrap_or_else(|| dsfront::protocol::DEFAULT_SOCKET.into()).into(),
        tok: std::sync::Arc::new(load_tokenizer(args)),
        delay: std::time::Duration::from_millis(parse_opt(args, "--delay-ms", 5u64)),
        prefill_tok_per_s: parse_opt(args, "--prefill-tps", 20000f64),
        max_context: parse_opt(args, "--max-context", 1048576u32),
        version: parse_opt(args, "--mock-version", dsfront::protocol::VERSION_REFUSE),
        seen: None,
        lease_max: dsfront::mock::MOCK_LEASES,
    };
    if let Err(e) = runtime().block_on(dsfront::mock::run(cfg)) {
        eprintln!("mock engine: {e}");
        std::process::exit(1);
    }
}

fn mock_node_stats(args: &[String]) {
    let (port, rank) = (parse_opt(args, "--port", 9760u16), parse_opt(args, "--rank", 0u32));
    if let Err(e) = runtime().block_on(dsfront::dashboard::mock_node_stats(port, rank)) {
        eprintln!("mock node sampler: {e}");
        std::process::exit(1);
    }
}

fn opt(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

/// Every value of a repeatable option.
fn opts(args: &[String], name: &str) -> Vec<String> {
    args.iter().enumerate().filter(|(_, a)| *a == name).filter_map(|(i, _)| args.get(i + 1).cloned()).collect()
}

/// --max-body-mb: the body limit in bytes (DeepSeek's 48 MiB unless raised).
fn max_body_bytes(args: &[String]) -> usize {
    let default_mb = dsfront::server::DEFAULT_MAX_BODY_BYTES >> 20;
    let mb = parse_opt(args, "--max-body-mb", default_mb);
    if !(1..=4096).contains(&mb) {
        eprintln!("bad value for --max-body-mb: {mb} (1 to 4096)");
        std::process::exit(2);
    }
    mb << 20
}

/// --vision: engine (the default: the engine encodes the media worker's pixels) or container (the rollback: the encoder at
/// --vision-addr answers rows). An explicit engine needs --media-addr; without it and without --vision, images are refused.
fn vision_opt(args: &[String]) -> Result<dsfront::vision::VisionKind, String> {
    use dsfront::vision::VisionKind;
    let kind = match opt(args, "--vision") {
        None => VisionKind::Engine,
        Some(v) => VisionKind::parse(&v).ok_or_else(|| format!("bad value for --vision: {v} (container or engine)"))?,
    };
    if kind == VisionKind::Engine && opt(args, "--vision").is_some() && opt(args, "--media-addr").is_none() {
        return Err("--vision engine needs --media-addr HOST:PORT (the media worker)".into());
    }
    Ok(kind)
}

/// --max-image-rows: 1 to what the engine's frame has room for (100 images of 1100 rows).
fn max_image_rows(args: &[String]) -> usize {
    use dsfront::vision::{DEFAULT_MAX_IMAGE_ROWS, MAX_TOTAL_IMAGE_ROWS};
    let n = parse_opt(args, "--max-image-rows", DEFAULT_MAX_IMAGE_ROWS);
    if !(1..=MAX_TOTAL_IMAGE_ROWS).contains(&n) {
        eprintln!("bad value for --max-image-rows: {n} (1 to {MAX_TOTAL_IMAGE_ROWS})");
        std::process::exit(2);
    }
    n
}

/// --max-image-rows-in-flight: from --max-image-rows (below it a full whole request could never run) up.
fn max_image_rows_in_flight(args: &[String]) -> usize {
    let one = max_image_rows(args);
    let n = parse_opt(args, "--max-image-rows-in-flight", dsfront::vision::DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT.max(one));
    if n < one {
        eprintln!("bad value for --max-image-rows-in-flight: {n} (not below --max-image-rows, {one})");
        std::process::exit(2);
    }
    n
}

#[cfg(test)]
mod limit_tests {
    use super::{max_body_bytes, max_image_rows, max_image_rows_in_flight, vision_opt};

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn request_limits() {
        assert_eq!(max_body_bytes(&args("dsfront serve")), 48 << 20, "the body limit is DeepSeek's 48 MiB unless raised");
        assert_eq!(max_body_bytes(&args("dsfront serve --max-body-mb 256")), 256 << 20);
        assert_eq!(max_image_rows(&args("dsfront serve")), 40_000);
        assert_eq!(max_image_rows(&args("dsfront serve --max-image-rows 99400")), 99_400);
        assert_eq!(max_image_rows_in_flight(&args("dsfront serve")), 80_000, "two full whole requests unless set");
        assert_eq!(max_image_rows_in_flight(&args("dsfront serve --max-image-rows-in-flight 200000")), 200_000);
        assert_eq!(max_image_rows_in_flight(&args("dsfront serve --max-image-rows 99400")), 99_400, "one full request always fits");
    }

    #[test]
    fn the_vision_flag() {
        use dsfront::vision::VisionKind;
        assert_eq!(vision_opt(&args("dsfront serve")), Ok(VisionKind::Engine), "the engine's encoder unless the rollback is asked");
        assert_eq!(vision_opt(&args("dsfront serve --media-addr 127.0.0.1:18951")), Ok(VisionKind::Engine));
        assert_eq!(vision_opt(&args("dsfront serve --vision container")), Ok(VisionKind::Container));
        assert_eq!(vision_opt(&args("dsfront serve --vision engine --media-addr 127.0.0.1:18951")), Ok(VisionKind::Engine));
        assert!(vision_opt(&args("dsfront serve --vision engine")).unwrap_err().contains("--media-addr"), "the engine's images come from the media worker");
        assert!(vision_opt(&args("dsfront serve --vision gpu")).unwrap_err().contains("container or engine"));
    }
}

fn load_tokenizer(args: &[String]) -> Tokenizer {
    let path = opt(args, "--tokenizer").unwrap_or_else(default_tokenizer);
    let t0 = Instant::now();
    let tok = Tokenizer::from_file(&path).unwrap_or_else(|e| {
        eprintln!("{e} (--tokenizer PATH names the checkpoint's tokenizer.json)");
        std::process::exit(1)
    });
    eprintln!("tokenizer loaded in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    tok
}

fn tokcheck(args: &[String]) {
    let path = args.get(2).unwrap_or_else(|| usage());
    let tok = load_tokenizer(args);
    let f = std::fs::File::open(path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(1)
    });
    let (mut n, mut bad, mut bad_decode, mut bytes, mut toks) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut secs = 0f64;
    for line in std::io::BufReader::new(f).lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(&line).expect("bad json line");
        let text = v["text"].as_str().expect("text");
        let want: Vec<u32> = v["ids"].as_array().expect("ids").iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let t0 = Instant::now();
        let got = tok.encode(text);
        secs += t0.elapsed().as_secs_f64();
        n += 1;
        bytes += text.len();
        toks += want.len();
        if got != want {
            bad += 1;
            if bad <= 10 {
                let k = got.iter().zip(want.iter()).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                let lo = k.saturating_sub(3);
                eprintln!(
                    "MISMATCH case {n} ({} bytes): first diff at token {k}\n  text: {:?}\n  want[{lo}..]: {:?}\n  got [{lo}..]: {:?}",
                    text.len(),
                    text.chars().take(200).collect::<String>(),
                    &want[lo..(k + 4).min(want.len())],
                    &got[lo..(k + 4).min(got.len())]
                );
            }
        }
        if tok.decode(&want) != text {
            bad_decode += 1;
            if bad_decode <= 5 {
                eprintln!("DECODE MISMATCH case {n}: {:?}", text.chars().take(120).collect::<String>());
            }
        }
    }
    println!(
        "{n} cases, {bad} encode mismatches, {bad_decode} decode mismatches; {toks} tokens, {:.1} MB in {:.2} s = {:.2} M tok/s",
        bytes as f64 / 1e6,
        secs,
        toks as f64 / secs / 1e6
    );
    if bad > 0 || bad_decode > 0 {
        std::process::exit(1);
    }
}

/// Compare encoding.rs with encoding.py's output (tools/gen_encoding_cases.py).
fn enccheck(args: &[String]) {
    use dsfront::encoding::{encode_messages, parse_message_from_completion_text, EncodeOptions, StreamCollect, StreamParser, ThinkingMode};
    use serde_json::Value;
    let path = args.get(2).unwrap_or_else(|| usage());
    let f = std::fs::File::open(path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(1)
    });
    let enc = encoding_opt(args, dsfront::encoding::Encoding::V41);
    let (mut n_enc, mut n_parse, mut n_stream, mut bad) = (0usize, 0usize, 0usize, 0usize);
    let mut rng = 0x9E3779B97F4A7C15u64;
    let mut report = |name: &str, what: String| {
        bad += 1;
        if bad <= 12 {
            eprintln!("MISMATCH {name}: {what}");
        }
    };
    let t0 = Instant::now();
    for line in std::io::BufReader::new(f).lines() {
        let line = line.unwrap();
        let c: Value = serde_json::from_str(&line).expect("bad json line");
        let name = c["name"].as_str().unwrap_or("?").to_string();
        let mode = ThinkingMode::parse(c["thinking_mode"].as_str().unwrap()).unwrap();
        match c["kind"].as_str() {
            Some("encode") => {
                n_enc += 1;
                let msgs = c["messages"].as_array().cloned().unwrap_or_default();
                let ctx = c["context"].as_array().cloned();
                let mut o = EncodeOptions::new(mode);
                o.context = ctx.as_deref();
                o.drop_thinking = c["drop_thinking"].as_bool().unwrap();
                o.add_default_bos_token = c["add_bos"].as_bool().unwrap();
                o.reasoning_effort = c.get("reasoning_effort");
                o.encoding = enc;
                let got = encode_messages(&msgs, &o);
                match (got, c.get("prompt")) {
                    (Ok((p, imgs)), Some(Value::String(want))) => {
                        if &p != want {
                            let k = p.chars().zip(want.chars()).position(|(a, b)| a != b).unwrap_or(p.len().min(want.len()));
                            let at = |s: &str| s.chars().skip(k.saturating_sub(20)).take(60).collect::<String>();
                            report(&name, format!("prompt differs at char {k}:\n  want {:?}\n  got  {:?}", at(want), at(&p)));
                        } else if Value::Array(imgs) != c["images"] {
                            report(&name, "image records differ".into());
                        }
                    }
                    (Err(e), Some(Value::String(_))) => report(&name, format!("port raised {e:?}, encoding.py did not")),
                    (Ok((p, _)), None) => {
                        report(&name, format!("encoding.py raised {}, port gave {:?}", c["error"], p.chars().take(80).collect::<String>()))
                    }
                    _ => {}
                }
            }
            Some("parse") => {
                n_parse += 1;
                let text = c["text"].as_str().unwrap();
                let got = parse_message_from_completion_text(text, mode, enc);
                let want = c.get("result");
                match (&got, want) {
                    (Ok(m), Some(w)) => {
                        let calls: Vec<(String, String)> = w["tool_calls"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|t| {
                                let name = t["function"]["name"].as_str().unwrap();
                                // 1017 reports a namespace beside the function; the port keeps it in the name
                                let name = match t.get("namespace").and_then(Value::as_str) {
                                    Some(ns) => format!("{ns}::{name}"),
                                    None => name.to_string(),
                                };
                                (name, t["function"]["arguments"].as_str().unwrap().to_string())
                            })
                            .collect();
                        if m.content != w["content"].as_str().unwrap()
                            || m.reasoning_content != w["reasoning_content"].as_str().unwrap()
                            || m.tool_calls != calls
                        {
                            report(&name, format!("parse differs: got {m:?}\n  want {w}"));
                        }
                    }
                    (Err(e), Some(_)) => report(&name, format!("port raised {e:?}, encoding.py did not")),
                    (Ok(m), None) => report(&name, format!("encoding.py raised {}, port gave {m:?}", c["error"])),
                    _ => {}
                }
                // The streaming parser, fed in random pieces, must agree wherever the reference parses.
                let chars: Vec<char> = text.chars().collect();
                let mut p = StreamParser::new(mode);
                let mut out = Vec::new();
                let mut i = 0;
                while i < chars.len() {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    let k = 1 + (rng % 9) as usize;
                    let piece: String = chars[i..(i + k).min(chars.len())].iter().collect();
                    p.push(&piece, &mut out);
                    i += k;
                }
                p.finish(&mut out);
                if let Ok(m) = got {
                    n_stream += 1;
                    let mut acc = StreamCollect::default();
                    acc.drain(&mut out);
                    let (r, ct, calls) = (acc.reasoning, acc.content, acc.calls);
                    if r != m.reasoning_content || ct != m.content || calls != m.tool_calls {
                        report(&name, format!("stream differs: reasoning {r:?} content {ct:?} calls {calls:?}\n  want {m:?}"));
                    }
                }
            }
            _ => panic!("unknown case kind"),
        }
    }
    println!(
        "{n_enc} encode cases, {n_parse} parse cases ({n_stream} also streamed): {bad} mismatches in {:.2} s",
        t0.elapsed().as_secs_f64()
    );
    if bad > 0 {
        std::process::exit(1);
    }
}

fn main() {
    dsfront::memory::fix_mmap_threshold();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("tokcheck") => tokcheck(&args),
        Some("enccheck") => enccheck(&args),
        Some("serve") => serve(&args),
        Some("mock-engine") => mock_engine(&args),
        Some("mock-node-stats") => mock_node_stats(&args),
        Some("admin") => admin(&args),
        Some("tokenize") => {
            let path = args.get(2).unwrap_or_else(|| usage());
            let tok = load_tokenizer(&args);
            let text = std::fs::read_to_string(path).expect("read");
            println!("{:?}", tok.encode(&text));
        }
        Some("tokbench") => {
            let path = args.get(2).unwrap_or_else(|| usage());
            let tok = load_tokenizer(&args);
            let raw = std::fs::read_to_string(path).expect("read");
            // a --dump-dir record: the prompt with its special ranges, as the server encodes it; any other file: plain text, no ranges
            let (text, ranges) = match serde_json::from_str::<serde_json::Value>(&raw) {
                Ok(v) if v["prompt"].is_string() && v["special_ranges"].is_array() => {
                    let ranges: Vec<std::ops::Range<usize>> = v["special_ranges"].as_array().unwrap().iter()
                        .map(|r| r[0].as_u64().unwrap() as usize..r[1].as_u64().unwrap() as usize).collect();
                    (v["prompt"].as_str().unwrap().to_string(), ranges)
                }
                _ => (raw, Vec::new()),
            };
            let reference = tok.encode_ids(&text, &ranges).unwrap_or_else(|e| panic!("{path}: {e}"));
            println!("{:.1} MB, {} special ranges", text.len() as f64 / 1e6, ranges.len());
            for threads in [1usize, 4, 16] {
                let t0 = Instant::now();
                let ids = tok.encode_ids_parallel(&text, &ranges, threads).expect("checked above");
                let s = t0.elapsed().as_secs_f64();
                let t1 = Instant::now();
                let whole = tok.encode_parallel(&text, threads);
                let s_whole = t1.elapsed().as_secs_f64();
                println!(
                    "threads {threads}: encode_ids_parallel {} tokens in {:.3} s = {:.2} M tok/s{}; encode_parallel (the whole text, added tokens matched) {} tokens in {:.3} s = {:.2} M tok/s",
                    ids.len(),
                    s,
                    ids.len() as f64 / s / 1e6,
                    if ids == reference { "" } else { "  (DIFFERS from the single-pass encoding)" },
                    whole.len(),
                    s_whole,
                    whole.len() as f64 / s_whole / 1e6
                );
            }
        }
        _ => usage(),
    }
}

#[cfg(test)]
mod tests {
    use super::{encoding_opt, opt, opts, parse_opt, retired_option_warnings};
    use dsfront::served;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    /// `dsfront serve` with none of the served settings given reads every one of them as the served value, and each can
    /// be given another value.
    #[test]
    fn serve_without_settings_is_the_served_configuration() {
        let a = args("dsfront serve");
        assert_eq!(opt(&a, "--model-name").unwrap_or_else(|| served::MODEL_NAME.into()), "deepseek-v4.1-flash-1214");
        assert_eq!(parse_opt(&a, "--max-tokens", served::MAX_TOKENS), 1_048_576u32);
        assert_eq!(parse_opt(&a, "--temperature", served::TEMPERATURE), 1.0f32);
        assert_eq!(parse_opt(&a, "--top-p", served::TOP_P), 1.0f32);
        assert_eq!(parse_opt(&a, "--front-mib", served::FRONT_MIB), 840usize);
        assert!(served::default_thinking(&a));
        let b = args("dsfront serve --max-tokens 32768 --no-thinking");
        assert_eq!(parse_opt(&b, "--max-tokens", served::MAX_TOKENS), 32768u32);
        assert!(!served::default_thinking(&b));
        assert!(retired_option_warnings(&a).is_empty() && retired_option_warnings(&b).is_empty());
    }

    /// `--effort` and `--encoding` are read by no route (every route renders through deepseek-recipe): `serve` leaves each and its
    /// value unread and says so in one warning line at its start, so a pico.env that still passes them starts the front end. The
    /// options after them are read as usual (`opt` and `opts` find an option by its name anywhere).
    #[test]
    fn serve_takes_and_ignores_the_options_no_route_reads() {
        let a = args("dsfront serve --effort 50 --encoding 1017 --listen 127.0.0.1:18891 --max-tokens 4096");
        assert_eq!(
            retired_option_warnings(&a),
            [
                "--effort is no longer used: a request with no effort gets deepseek-recipe's default (75)",
                "--encoding is no longer used: deepseek-recipe renders V4.1-1017",
            ]
        );
        assert_eq!(opts(&a, "--listen"), vec!["127.0.0.1:18891".to_string()], "a guard: the options after them are read");
        assert_eq!(parse_opt(&a, "--max-tokens", served::MAX_TOKENS), 4096u32);
        let b = args("dsfront serve --effort 50 --listen 127.0.0.1:18892");
        assert_eq!(retired_option_warnings(&b).len(), 1);
        assert_eq!(opt(&b, "--listen").as_deref(), Some("127.0.0.1:18892"));
        assert!(retired_option_warnings(&args("dsfront serve --model-name effort")).is_empty(), "a value is no option");
    }

    /// enccheck keeps v4.1 as its default: its case files without a flag are made with that encoding.
    #[test]
    fn enccheck_default_is_v41() {
        assert_eq!(encoding_opt(&args("dsfront enccheck f"), dsfront::encoding::Encoding::V41), dsfront::encoding::Encoding::V41);
    }
}
