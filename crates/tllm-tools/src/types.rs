//! Shared tool types.

use futures_util::future::BoxFuture;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

fn default_parameters() -> Value {
    json!({"type": "object", "properties": {}})
}

/// A tool definition (name, description, JSON Schema for the arguments).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDef {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema describing the arguments object.
    #[serde(default = "default_parameters")]
    pub parameters: Value,
}

impl ToolDef {
    /// Convert to the OpenAI chat-completions tool shape:
    /// `{"type":"function","function":{name,description,parameters}}`.
    pub fn to_openai(&self) -> Value {
        let mut f = serde_json::Map::new();
        f.insert("name".into(), Value::String(self.name.clone()));
        if let Some(d) = &self.description {
            f.insert("description".into(), Value::String(d.clone()));
        }
        f.insert("parameters".into(), self.parameters.clone());
        json!({"type": "function", "function": Value::Object(f)})
    }

    /// Parse the OpenAI tool shape. Also accepts the bare `{name,description,parameters}` object.
    pub fn from_openai(v: &Value) -> anyhow::Result<ToolDef> {
        let f = match v.get("function") {
            Some(f) => {
                if let Some(t) = v.get("type").and_then(Value::as_str) {
                    anyhow::ensure!(t == "function", "unsupported tool type {t:?}");
                }
                f
            }
            None => v,
        };
        let name = f
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tool definition missing function.name"))?
            .to_string();
        let description = f.get("description").and_then(Value::as_str).map(str::to_string);
        let parameters = match f.get("parameters") {
            Some(Value::Null) | None => default_parameters(),
            Some(p) => p.clone(),
        };
        Ok(ToolDef { name, description, parameters })
    }
}

/// Result of a tool invocation.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ToolOutput {
    pub content: String,
    #[serde(default)]
    pub is_error: bool,
}

impl ToolOutput {
    pub fn ok(content: impl Into<String>) -> Self {
        ToolOutput { content: content.into(), is_error: false }
    }
    pub fn error(content: impl Into<String>) -> Self {
        ToolOutput { content: content.into(), is_error: true }
    }
}

/// Something that can list and invoke tools.
pub trait ToolInvoker: Send + Sync {
    fn call<'a>(&'a self, name: &'a str, args: Value) -> BoxFuture<'a, anyhow::Result<ToolOutput>>;
    fn tools(&self) -> Vec<ToolDef>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openai_round_trip() {
        let t = ToolDef {
            name: "get_weather".into(),
            description: Some("Weather lookup".into()),
            parameters: json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}),
        };
        let o = t.to_openai();
        assert_eq!(o["type"], "function");
        assert_eq!(o["function"]["name"], "get_weather");
        assert_eq!(o["function"]["parameters"]["required"][0], "city");
        assert_eq!(ToolDef::from_openai(&o).unwrap(), t);

        let bare = ToolDef { name: "x".into(), description: None, parameters: default_parameters() };
        let o = bare.to_openai();
        assert!(o["function"].get("description").is_none());
        assert_eq!(ToolDef::from_openai(&o).unwrap(), bare);
        assert_eq!(ToolDef::from_openai(&json!({"name":"x"})).unwrap(), bare);
        assert!(ToolDef::from_openai(&json!({"type":"function","function":{}})).is_err());

        let s = serde_json::to_string(&t).unwrap();
        assert_eq!(serde_json::from_str::<ToolDef>(&s).unwrap(), t);
    }
}
