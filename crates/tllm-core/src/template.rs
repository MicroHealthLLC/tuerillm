//! Chat templates: renders the Jinja template shipped inside the GGUF
//! (`tokenizer.chat_template`) with minijinja, Python-compatible string methods enabled,
//! and the helpers HF templates expect (`raise_exception`, `strftime_now`).

use anyhow::{Context, Result};
use minijinja::{Environment, Error, ErrorKind, Value};
use serde_json::Value as Json;

pub struct ChatTemplate {
    env: Environment<'static>,
    pub bos_token: String,
    pub eos_token: String,
}

#[derive(Debug, Clone, Default)]
pub struct RenderOptions {
    pub add_generation_prompt: bool,
    pub tools: Option<Json>,
    /// `reasoning_effort` from the request (both NemoChonk and Glimmer read it).
    pub reasoning_effort: Option<String>,
    /// Extra template kwargs (`chat_template_kwargs` in the request).
    pub extra: serde_json::Map<String, Json>,
}

impl ChatTemplate {
    pub fn new(source: &str, bos: &str, eos: &str) -> Result<Self> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", |fmt: String| -> String { strftime_now(&fmt) });
        // HF `apply_chat_template` compiles with `trim_blocks=True, lstrip_blocks=True`; templates are written for it.
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        // HF's `{% generation %}…{% endgeneration %}` only marks assistant spans for
        // training masks; it has no effect on rendering, so drop the tags.
        let tags = fancy_regex::Regex::new(r"\{%-?\s*(end)?generation\s*-?%\}").expect("static regex");
        let source = tags.replace_all(source, "").into_owned();
        env.add_template_owned("chat", source).context("chat template does not compile")?;
        Ok(Self { env, bos_token: bos.into(), eos_token: eos.into() })
    }

    pub fn render(&self, messages: &Json, opts: &RenderOptions) -> Result<String> {
        let messages = normalize_messages(messages);
        let mut ctx = serde_json::Map::new();
        ctx.insert("messages".into(), messages);
        ctx.insert("add_generation_prompt".into(), Json::Bool(opts.add_generation_prompt));
        ctx.insert("bos_token".into(), Json::String(self.bos_token.clone()));
        ctx.insert("eos_token".into(), Json::String(self.eos_token.clone()));
        if let Some(t) = &opts.tools {
            if t.as_array().is_some_and(|a| !a.is_empty()) {
                ctx.insert("tools".into(), t.clone());
            }
        }
        if let Some(r) = &opts.reasoning_effort {
            ctx.insert("reasoning_effort".into(), Json::String(r.clone()));
        }
        for (k, v) in &opts.extra {
            ctx.insert(k.clone(), v.clone());
        }
        let tmpl = self.env.get_template("chat")?;
        tmpl.render(Value::from_serialize(&ctx)).map_err(|e| anyhow::anyhow!("chat template: {e:#}"))
    }
}

/// OpenAI sends tool-call arguments as a JSON *string*; several templates (Glimmer's
/// explicitly) need a mapping. Parse them so every template sees objects.
fn normalize_messages(messages: &Json) -> Json {
    let mut m = messages.clone();
    if let Some(arr) = m.as_array_mut() {
        for msg in arr {
            if let Some(calls) = msg.get_mut("tool_calls").and_then(Json::as_array_mut) {
                for c in calls {
                    if let Some(f) = c.get_mut("function") {
                        if let Some(Json::String(s)) = f.get("arguments") {
                            let parsed = serde_json::from_str::<Json>(s).unwrap_or(Json::Object(Default::default()));
                            f["arguments"] = parsed;
                        }
                    }
                }
            }
        }
    }
    m
}

fn strftime_now(fmt: &str) -> String {
    // Minimal strftime for the patterns templates use (%Y %m %d %B %b %H %M).
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let days = (secs / 86400) as i64;
    let (y, mo, d) = civil_from_days(days);
    let months = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let (h, mi) = ((secs % 86400) / 3600, (secs % 3600) / 60);
    fmt.replace("%Y", &y.to_string())
        .replace("%m", &format!("{mo:02}"))
        .replace("%d", &format!("{d:02}"))
        .replace("%B", months[(mo - 1) as usize])
        .replace("%b", &months[(mo - 1) as usize][..3])
        .replace("%H", &format!("{h:02}"))
        .replace("%M", &format!("{mi:02}"))
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn renders_simple_template_with_tools() {
        let src = "{{ bos_token }}{% if tools %}[AVAILABLE_TOOLS]{{ tools | tojson }}[/AVAILABLE_TOOLS]{% endif %}{% for m in messages %}{% if m.role == 'user' %}[INST]{{ m.content | trim }}[/INST]{% elif m.tool_calls %}{% for c in m.tool_calls %}[TOOL_CALLS]{{ c.function.name }}[ARGS]{{ c.function.arguments | tojson }}{% endfor %}{% else %}{{ m.content }}{{ eos_token }}{% endif %}{% endfor %}";
        let t = ChatTemplate::new(src, "<s>", "</s>").unwrap();
        let msgs = json!([
            {"role": "user", "content": " hi "},
            {"role": "assistant", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{\"x\":1}"}}]}
        ]);
        let tools = json!([{"type": "function", "function": {"name": "f"}}]);
        let out = t.render(&msgs, &RenderOptions { tools: Some(tools), ..Default::default() }).unwrap();
        assert!(out.starts_with("<s>[AVAILABLE_TOOLS]"));
        assert!(out.contains("[INST]hi[/INST]"));
        assert!(out.contains("[TOOL_CALLS]f[ARGS]{\"x\":1}"), "{out}");
    }

    /// Ripple-65B-Preview's ChatML template (system + tools, reasoning re-injection, tool calls/responses).
    #[test]
    fn ripple_template_renders_tools_reasoning_and_tool_calls() {
        let src = include_str!("../tests/data/ripple_chat_template.jinja");
        let t = ChatTemplate::new(src, "<|endoftext|>", "<|im_end|>").unwrap();
        let tools =
            json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]);
        let msgs = json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "reasoning_content": "Need a tool.",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "4C"}
        ]);
        let out = t
            .render(&msgs, &RenderOptions { add_generation_prompt: true, tools: Some(tools), ..Default::default() })
            .unwrap();
        assert!(out.starts_with("<|im_start|>system\nBe brief.\n\n# Tools\n"), "{out}");
        assert!(out.contains("<|im_start|>user\nWeather in Oslo?<|im_end|>\n"), "{out}");
        // minijinja's `tojson` is compact (`{"city":"Oslo"}`); HF/Python renders `{"city": "Oslo"}`.
        assert!(
            out.contains("<|im_start|>assistant\n<think>\nNeed a tool.\n</think>\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Oslo\"}}\n</tool_call><|im_end|>\n"),
            "{out}"
        );
        assert!(out.contains("<|im_start|>user\n<tool_response>\n4C\n</tool_response><|im_end|>\n"), "{out}");
        assert!(out.ends_with("<|im_start|>assistant\n"), "{out}");
        // No tools: plain system turn, no `# Tools` block.
        let plain = t
            .render(
                &json!([{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]),
                &RenderOptions::default(),
            )
            .unwrap();
        assert_eq!(plain, "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n");
    }

    /// Nemotron-Labs-Cascade-3 (Nemotron-H) ChatML template: thinking vs instruct generation prompts,
    /// Qwen3-Coder XML tool schema/calls, and tool responses.
    #[test]
    fn nemotron_h_template_renders_think_modes_tools_and_calls() {
        let src = include_str!("../tests/data/nemotron_h_chat_template.jinja");
        let t = ChatTemplate::new(src, "<s>", "<|im_end|>").unwrap();
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City"}}, "required": ["city"]}}}]);
        let msgs = json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "reasoning_content": "Need a tool.",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "4C"}
        ]);
        let out = t
            .render(&msgs, &RenderOptions { add_generation_prompt: true, tools: Some(tools), ..Default::default() })
            .unwrap();
        assert!(out.starts_with("<|im_start|>system\nBe brief.\n\n# Tools\n"), "{out}");
        assert!(out.contains("<function>\n<name>get_weather</name>"), "{out}");
        assert!(out.contains("<required>[\"city\"]</required>"), "{out}");
        assert!(
            out.contains("<|im_start|>assistant\n<think>Need a tool.</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n"),
            "{out}"
        );
        assert!(out.contains("<|im_start|>tool\n<tool_response>\n4C\n</tool_response>\n<|im_end|>\n"), "{out}");
        assert!(out.ends_with("<|im_start|>assistant\n<think>"), "{out}");
        let mut extra = serde_json::Map::new();
        extra.insert("enable_thinking".into(), json!(false));
        let plain = t
            .render(
                &json!([{"role": "user", "content": "hi"}]),
                &RenderOptions { add_generation_prompt: true, extra, ..Default::default() },
            )
            .unwrap();
        assert_eq!(
            plain,
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
    }

    /// Nemotron-Labs-Dory2.0-4B template (ChatML, `<think>` generation prompt, `medium_effort` switch).
    #[test]
    fn dory2_template_renders_think_prompt_and_history() {
        let src = include_str!("../tests/data/dory2_chat_template.jinja");
        let t = ChatTemplate::new(src, "<s>", "<|im_end|>").unwrap();
        let msgs = json!([
            {"role": "user", "content": "What is 17*23?"},
            {"role": "assistant", "content": "391", "reasoning_content": "17*23 = 391."},
            {"role": "user", "content": "And 5*5?"}
        ]);
        let out = t.render(&msgs, &RenderOptions { add_generation_prompt: true, ..Default::default() }).unwrap();
        assert!(out.contains("<|im_start|>user\nWhat is 17*23?<|im_end|>\n"), "{out}");
        assert!(out.contains("<|im_start|>user\nAnd 5*5?<|im_end|>\n"), "{out}");
        assert!(out.ends_with("<|im_start|>assistant\n<think>\n"), "{out}");
        let mut extra = serde_json::Map::new();
        extra.insert("enable_thinking".into(), json!(false));
        let plain = t
            .render(
                &json!([{"role": "user", "content": "hi"}]),
                &RenderOptions { add_generation_prompt: true, extra, ..Default::default() },
            )
            .unwrap();
        assert!(plain.ends_with("<|im_start|>assistant\n<think></think>"), "{plain}");
    }

    #[test]
    fn raise_exception_surfaces() {
        let t = ChatTemplate::new("{{ raise_exception('nope') }}", "", "").unwrap();
        assert!(t.render(&json!([]), &RenderOptions::default()).unwrap_err().to_string().contains("nope"));
    }

    #[test]
    fn date() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_812), (2026, 12, 25));
    }

    /// Render a real GGUF template: TLLM_TEMPLATE=path cargo test -- --ignored
    #[test]
    #[ignore]
    fn real_template() {
        let src = std::fs::read_to_string(std::env::var("TLLM_TEMPLATE").unwrap()).unwrap();
        let t = ChatTemplate::new(&src, "<s>", "</s>").unwrap();
        let msgs = json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "18C"}]);
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "description": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]);
        let out = t
            .render(&msgs, &RenderOptions { add_generation_prompt: true, tools: Some(tools), ..Default::default() })
            .unwrap();
        println!("{out}");
        assert!(out.contains("get_weather"));
    }
}
