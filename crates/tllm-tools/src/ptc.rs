//! Programmatic tool calling (PTC).
//!
//! The model writes JavaScript that calls tools; the script runs in an embedded
//! pure-Rust engine (Boa) and only its final result goes back to the model.
//! The sandbox exposes no filesystem, network, timers, or host access — only a
//! global `tools` object, `callTool(name, args)`, and a capturing `console`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use boa_engine::object::ObjectInitializer;
use boa_engine::property::Attribute;
use boa_engine::vm::RuntimeLimits;
use boa_engine::{
    js_string, Context, JsError, JsNativeError, JsNativeErrorKind, JsResult, JsString, JsValue, NativeFunction, Source,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::types::{ToolDef, ToolInvoker};

/// Resource limits for one script run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PtcLimits {
    pub timeout_ms: u64,
    pub max_tool_calls: usize,
    /// Cap on captured console output and on the serialized result.
    pub max_output_bytes: usize,
    pub loop_iteration_limit: u64,
    pub recursion_limit: usize,
}

impl Default for PtcLimits {
    fn default() -> Self {
        PtcLimits {
            timeout_ms: 30_000,
            max_tool_calls: 50,
            max_output_bytes: 64 * 1024,
            loop_iteration_limit: 10_000_000,
            recursion_limit: 512,
        }
    }
}

/// One tool call made by a script.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PtcCall {
    pub name: String,
    pub args: Value,
    pub ok: bool,
}

/// Outcome of [`run_script`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PtcResult {
    pub result: Option<Value>,
    /// `console.log` (and friends) output, one entry per call.
    pub logs: Vec<String>,
    pub tool_calls: Vec<PtcCall>,
    pub error: Option<String>,
}

/// State shared between the async caller and the script thread.
struct Shared {
    invoker: Arc<dyn ToolInvoker>,
    handle: tokio::runtime::Handle,
    limits: PtcLimits,
    cancelled: AtomicBool,
    calls_made: AtomicUsize,
    calls: Mutex<Vec<PtcCall>>,
    logs: Mutex<(Vec<String>, usize, bool)>, // (lines, bytes, truncated-marker-emitted)
}

impl Shared {
    fn log(&self, line: String) {
        let mut g = self.logs.lock().unwrap();
        let (lines, bytes, truncated) = &mut *g;
        if *truncated {
            return;
        }
        let max = self.limits.max_output_bytes;
        if *bytes + line.len() > max {
            let room = max.saturating_sub(*bytes);
            let cut = truncate_str(&line, room);
            if !cut.is_empty() {
                lines.push(cut.to_string());
            }
            lines.push("[log output truncated]".to_string());
            *bytes = max;
            *truncated = true;
        } else {
            *bytes += line.len();
            lines.push(line);
        }
    }

    fn call_tool(&self, name: &str, args: Value) -> Result<Value, String> {
        if self.cancelled.load(Ordering::SeqCst) {
            return Err("script cancelled".into());
        }
        let n = self.calls_made.fetch_add(1, Ordering::SeqCst);
        if n >= self.limits.max_tool_calls {
            return Err(format!("max_tool_calls ({}) exceeded", self.limits.max_tool_calls));
        }
        let res = self.handle.block_on(self.invoker.call(name, args.clone()));
        if self.cancelled.load(Ordering::SeqCst) {
            return Err("script cancelled".into());
        }
        let (ok, out) = match res {
            Ok(o) if !o.is_error => (true, Ok(serde_json::from_str(&o.content).unwrap_or(Value::String(o.content)))),
            Ok(o) => (false, Err(format!("tool {name} failed: {}", o.content))),
            Err(e) => (false, Err(format!("tool {name} failed: {e:#}"))),
        };
        self.calls.lock().unwrap().push(PtcCall { name: name.to_string(), args, ok });
        out
    }
}

fn truncate_str(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn js_err(msg: impl Into<String>) -> JsError {
    JsNativeError::error().with_message(msg.into()).into()
}

fn error_string(err: &JsError, ctx: &mut Context) -> String {
    match err.try_native(ctx) {
        Ok(n) => n.to_string(),
        Err(_) => err.to_string(),
    }
}

fn value_to_log(v: &JsValue, ctx: &mut Context) -> String {
    if let Some(s) = v.as_string() {
        return s.to_std_string_escaped();
    }
    if v.is_object() && !v.is_callable() {
        if let Ok(Some(j)) = v.to_json(ctx) {
            return j.to_string();
        }
    }
    v.display().to_string()
}

fn install_globals(ctx: &mut Context, shared: &Arc<Shared>) -> JsResult<()> {
    // tools.<name>(args) and callTool(name, args)
    let make_tool_fn = |name: Option<String>, shared: Arc<Shared>| {
        // SAFETY: the closure captures no GC-traced values (only Arc<Shared> and a String).
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — boa NativeFunction closure captures only Arc<Shared> and String/&str (no GC values)
        unsafe {
            NativeFunction::from_closure(move |_this, args, ctx| {
                let (tool, arg) = match &name {
                    Some(n) => (n.clone(), args.first()),
                    None => {
                        let n = args
                            .first()
                            .and_then(JsValue::as_string)
                            .ok_or_else(|| js_err("callTool(name, args): name must be a string"))?;
                        (n.to_std_string_escaped(), args.get(1))
                    }
                };
                let json_args = match arg {
                    None => json!({}),
                    Some(v) if v.is_undefined() || v.is_null() => json!({}),
                    Some(v) => v.to_json(ctx)?.unwrap_or_else(|| json!({})),
                };
                match shared.call_tool(&tool, json_args) {
                    Ok(v) => JsValue::from_json(&v, ctx),
                    Err(e) => Err(js_err(e)),
                }
            })
        }
    };

    let tool_defs = shared.invoker.tools();
    let mut init = ObjectInitializer::new(ctx);
    for t in &tool_defs {
        init.function(make_tool_fn(Some(t.name.clone()), shared.clone()), JsString::from(t.name.as_str()), 1);
    }
    let tools_obj = init.build();
    ctx.register_global_property(js_string!("tools"), tools_obj, Attribute::all())?;
    ctx.register_global_callable(js_string!("callTool"), 2, make_tool_fn(None, shared.clone()))?;

    // console.log / info / warn / error / debug
    let make_log_fn = |prefix: &'static str, shared: Arc<Shared>| {
        // SAFETY: captures only Arc<Shared> and a &'static str.
        // noopengrep: mh.opengrep.rust.lang.security.unsafe-usage.unsafe-usage — boa NativeFunction closure captures only Arc<Shared> and String/&str (no GC values)
        unsafe {
            NativeFunction::from_closure(move |_this, args, ctx| {
                let parts: Vec<String> = args.iter().map(|a| value_to_log(a, ctx)).collect();
                shared.log(format!("{prefix}{}", parts.join(" ")));
                Ok(JsValue::undefined())
            })
        }
    };
    let mut init = ObjectInitializer::new(ctx);
    for (name, prefix) in [("log", ""), ("info", ""), ("debug", ""), ("warn", "[warn] "), ("error", "[error] ")] {
        init.function(make_log_fn(prefix, shared.clone()), JsString::from(name), 0);
    }
    let console = init.build();
    ctx.register_global_property(js_string!("console"), console, Attribute::all())?;
    Ok(())
}

/// Settle `value` if it is a promise by running the job queue.
fn settle(value: JsValue, ctx: &mut Context) -> JsResult<JsValue> {
    let Some(p) = value.as_promise() else { return Ok(value) };
    ctx.run_jobs()?;
    match p.state() {
        boa_engine::builtins::promise::PromiseState::Fulfilled(v) => Ok(v),
        boa_engine::builtins::promise::PromiseState::Rejected(e) => Err(JsError::from_opaque(e)),
        boa_engine::builtins::promise::PromiseState::Pending => Err(js_err("promise never settled")),
    }
}

fn is_syntax_error(err: &JsError, ctx: &mut Context) -> bool {
    matches!(err.try_native(ctx), Ok(n) if matches!(n.kind(), JsNativeErrorKind::Syntax))
}

/// Runs on the dedicated script thread.
fn run_in_thread(code: &str, shared: &Arc<Shared>) -> Result<Option<Value>, String> {
    let mut ctx = Context::default();
    let mut rl = RuntimeLimits::default();
    rl.set_loop_iteration_limit(shared.limits.loop_iteration_limit);
    rl.set_recursion_limit(shared.limits.recursion_limit);
    ctx.set_runtime_limits(rl);
    let ctx = &mut ctx;
    install_globals(ctx, shared).map_err(|e| error_string(&e, ctx))?;

    let run = |ctx: &mut Context| -> JsResult<JsValue> {
        let mut value = match ctx.eval(Source::from_bytes(code)) {
            Ok(v) => v,
            // Top-level `await` is a syntax error in a classic script: retry inside an async IIFE
            // (the script then needs an explicit `return` to produce a result).
            Err(e) if code.contains("await") && is_syntax_error(&e, ctx) => {
                let wrapped = format!("(async () => {{\n{code}\n}})()");
                ctx.eval(Source::from_bytes(&wrapped)).map_err(|_| e)?
            }
            Err(e) => return Err(e),
        };
        if value.is_undefined() {
            let main = ctx.global_object().get(js_string!("main"), ctx)?;
            if let Some(f) = main.as_callable() {
                value = f.call(&JsValue::undefined(), &[], ctx)?;
            }
        }
        settle(value, ctx)
    };
    let value = run(ctx).map_err(|e| error_string(&e, ctx))?;
    let json = value.to_json(ctx).map_err(|e| error_string(&e, ctx))?;
    Ok(json.map(|j| {
        let max = shared.limits.max_output_bytes;
        let s = j.to_string();
        if s.len() > max {
            Value::String(format!("{}... [result truncated, {} bytes total]", truncate_str(&s, max), s.len()))
        } else {
            j
        }
    }))
}

/// Run a model-written script with access to `invoker`'s tools.
///
/// Must be called from within a Tokio runtime.
pub async fn run_script(code: &str, invoker: Arc<dyn ToolInvoker>, limits: PtcLimits) -> PtcResult {
    let timeout = Duration::from_millis(limits.timeout_ms);
    let shared = Arc::new(Shared {
        invoker,
        handle: tokio::runtime::Handle::current(),
        limits,
        cancelled: AtomicBool::new(false),
        calls_made: AtomicUsize::new(0),
        calls: Mutex::new(Vec::new()),
        logs: Mutex::new((Vec::new(), 0, false)),
    });
    let (tx, rx) = tokio::sync::oneshot::channel();
    let code_owned = code.to_string();
    let thread_shared = shared.clone();
    let spawned = std::thread::Builder::new().name("tllm-ptc".into()).stack_size(64 * 1024 * 1024).spawn(move || {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_in_thread(&code_owned, &thread_shared)))
            .unwrap_or_else(|_| Err("script engine panicked".into()));
        let _ = tx.send(r);
    });

    let outcome = match spawned {
        Err(e) => Err(format!("failed to start script thread: {e}")),
        Ok(_) => match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(r)) => r,
            Ok(Err(_)) => Err("script thread exited unexpectedly".into()),
            Err(_) => {
                shared.cancelled.store(true, Ordering::SeqCst);
                Err("timeout".into())
            }
        },
    };
    shared.cancelled.store(true, Ordering::SeqCst);
    let (result, error) = match outcome {
        Ok(v) => (v, None),
        Err(e) => (None, Some(e)),
    };
    let logs = shared.logs.lock().unwrap().0.clone();
    let tool_calls = shared.calls.lock().unwrap().clone();
    PtcResult { result, logs, tool_calls, error }
}

/// Tool definition for exposing PTC to the model as a `run_code` tool.
pub fn ptc_tool_def() -> ToolDef {
    ToolDef {
        name: "run_code".into(),
        description: Some(
            "Run a JavaScript program that can call the other available tools, then return only its final result. \
             Use it to chain, loop over, filter, or aggregate tool results without putting intermediate output \
             in the conversation. Call a tool with `await tools.server__tool({...})` or `tools.server__tool({...})` \
             (calls are synchronous; `await` is optional), or `callTool(\"server__tool\", {...})`. A tool returns parsed \
             JSON when its output is JSON, otherwise a string; a failing tool throws an Error. \
             The result is the value of the script's last expression, or, if the script defines \
             `async function main()`, the value main() returns. `console.log` output is captured and returned. \
             No filesystem, network, timers, or imports are available."
                .into(),
        ),
        parameters: json!({
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "JavaScript source to execute."}
            },
            "required": ["code"]
        }),
    }
}

/// Like [`ptc_tool_def`], with the callable tools listed in the description.
pub fn ptc_tool_def_for(tools: &[ToolDef]) -> ToolDef {
    let mut def = ptc_tool_def();
    if !tools.is_empty() {
        let mut d = def.description.take().unwrap_or_default();
        d.push_str("\n\nAvailable functions:");
        for t in tools {
            d.push_str(&format!("\n- tools.{}(args: {})", t.name, t.parameters));
            if let Some(desc) = &t.description {
                d.push_str(&format!(" — {}", desc.lines().next().unwrap_or("")));
            }
        }
        def.description = Some(d);
    }
    def
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ToolOutput;
    use futures_util::future::BoxFuture;

    struct Mock;

    impl ToolInvoker for Mock {
        fn call<'a>(&'a self, name: &'a str, args: Value) -> BoxFuture<'a, anyhow::Result<ToolOutput>> {
            Box::pin(async move {
                match name {
                    "db__get" => {
                        let id = args["id"].as_i64().unwrap_or(0);
                        Ok(ToolOutput::ok(json!({"id": id, "price": id * 10}).to_string()))
                    }
                    "db__echo" => Ok(ToolOutput::ok(args["text"].as_str().unwrap_or("").to_string())),
                    "db__fail" => Ok(ToolOutput::error("nope")),
                    "db__slow" => {
                        tokio::time::sleep(Duration::from_millis(400)).await;
                        Ok(ToolOutput::ok("late"))
                    }
                    _ => anyhow::bail!("unknown tool"),
                }
            })
        }
        fn tools(&self) -> Vec<ToolDef> {
            ["db__get", "db__echo", "db__fail", "db__slow"]
                .iter()
                .map(|n| ToolDef { name: n.to_string(), description: None, parameters: json!({"type":"object"}) })
                .collect()
        }
    }

    fn mock() -> Arc<dyn ToolInvoker> {
        Arc::new(Mock)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn loop_and_aggregate() {
        let code = r#"
            let total = 0;
            const expensive = [];
            for (let i = 1; i <= 5; i++) {
                const r = tools.db__get({id: i});
                total += r.price;
                if (r.price > 30) expensive.push(r.id);
            }
            const s = callTool("db__echo", {text: "hello"});
            ({total, expensive, s})
        "#;
        let r = run_script(code, mock(), PtcLimits::default()).await;
        assert_eq!(r.error, None);
        assert_eq!(r.result, Some(json!({"total": 150, "expensive": [4, 5], "s": "hello"})));
        assert_eq!(r.tool_calls.len(), 6);
        assert!(r.tool_calls.iter().all(|c| c.ok));
        assert_eq!(r.tool_calls[0].args, json!({"id": 1}));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn console_log_capture_and_limit() {
        let r =
            run_script(r#"console.log("a", 1, {x: [2]}); console.error("bad"); 7"#, mock(), PtcLimits::default()).await;
        assert_eq!(r.error, None);
        assert_eq!(r.logs, vec!["a 1 {\"x\":[2]}".to_string(), "[error] bad".to_string()]);
        assert_eq!(r.result, Some(json!(7)));

        let limits = PtcLimits { max_output_bytes: 20, ..Default::default() };
        let r =
            run_script(r#"for (let i = 0; i < 100; i++) console.log("line " + i); "x".repeat(100)"#, mock(), limits)
                .await;
        assert!(r.logs.len() < 10, "{:?}", r.logs);
        assert_eq!(r.logs.last().unwrap(), "[log output truncated]");
        assert!(r.result.unwrap().as_str().unwrap().contains("result truncated"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn max_tool_calls_and_tool_errors() {
        let limits = PtcLimits { max_tool_calls: 3, ..Default::default() };
        let r = run_script("for (let i = 0; i < 10; i++) tools.db__get({id: i}); 1", mock(), limits.clone()).await;
        assert!(r.error.as_deref().unwrap().contains("max_tool_calls"), "{:?}", r.error);
        assert_eq!(r.tool_calls.len(), 3);

        // tool errors are catchable JS errors
        let r = run_script(
            r#"let m; try { tools.db__fail({}) } catch (e) { m = "caught: " + e.message } m"#,
            mock(),
            limits,
        )
        .await;
        assert_eq!(r.result, Some(json!("caught: tool db__fail failed: nope")));
        assert!(!r.tool_calls[0].ok);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn infinite_loop_is_stopped() {
        let limits = PtcLimits { loop_iteration_limit: 100_000, ..Default::default() };
        let r = run_script("while (true) {}", mock(), limits.clone()).await;
        assert!(r.error.is_some());
        assert!(r.result.is_none());
        let r = run_script("function f(n) { return f(n + 1) } f(0)", mock(), limits).await;
        assert!(r.error.is_some());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn timeout_stops_script_and_blocks_further_tool_calls() {
        let limits = PtcLimits { timeout_ms: 150, ..Default::default() };
        let r = run_script("tools.db__slow({}); tools.db__get({id: 1}); 1", mock(), limits).await;
        assert_eq!(r.error.as_deref(), Some("timeout"));
        // let the abandoned thread finish its slow call; it must not get to call db__get
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(r.tool_calls.is_empty());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn async_main_and_top_level_await() {
        let code = r#"
            async function main() {
                const a = await tools.db__get({id: 2});
                const b = await Promise.resolve(tools.db__get({id: 3}));
                console.log("in main");
                return a.price + b.price;
            }
        "#;
        let r = run_script(code, mock(), PtcLimits::default()).await;
        assert_eq!(r.error, None);
        assert_eq!(r.result, Some(json!(50)));
        assert_eq!(r.logs, vec!["in main"]);

        let r =
            run_script("const x = await tools.db__get({id: 4}); return x.price;", mock(), PtcLimits::default()).await;
        assert_eq!(r.error, None);
        assert_eq!(r.result, Some(json!(40)));

        let r = run_script("async function main() { throw new Error('bad') }", mock(), PtcLimits::default()).await;
        assert!(r.error.unwrap().contains("bad"));
    }

    #[test]
    fn tool_def_shape() {
        let d = ptc_tool_def();
        assert_eq!(d.name, "run_code");
        assert_eq!(d.parameters["required"][0], "code");
        assert!(d.description.unwrap().contains("tools.server__tool"));
        let d = ptc_tool_def_for(&Mock.tools());
        assert!(d.description.unwrap().contains("tools.db__get"));
    }
}
