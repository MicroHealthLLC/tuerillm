//! tllm-tools: tool plumbing for TueriLLM.
//!
//! * [`types`] — shared tool definitions and the [`ToolInvoker`] trait.
//! * [`mcp`] — a Model Context Protocol client (stdio + Streamable HTTP) and
//!   [`McpHub`], which aggregates many servers behind one [`ToolInvoker`].
//! * [`ptc`] (feature `ptc`) — programmatic tool calling: model-written
//!   JavaScript, run in an embedded pure-Rust engine (Boa), that calls tools.

pub mod mcp;
#[cfg(feature = "ptc")]
pub mod ptc;
pub mod types;

pub use mcp::{McpClient, McpHub, McpServerConfig, McpTransport};
#[cfg(feature = "ptc")]
pub use ptc::{ptc_tool_def, run_script, PtcCall, PtcLimits, PtcResult};
pub use types::{ToolDef, ToolInvoker, ToolOutput};
