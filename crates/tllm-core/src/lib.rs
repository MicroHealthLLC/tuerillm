//! TueriLLM core.
//!
//! Everything here is pure Rust and runs without a GPU, so the scheduling, memory
//! planning, tokenization and parsing logic is unit-tested on any machine. The CUDA
//! backend (`tllm-cuda`) plugs in through [`engine::Backend`].

pub mod arch;
pub mod autotune;
pub mod catalog;
pub mod config;
pub mod desktop;
pub mod device_sample;
pub mod dory2_ref;
pub mod engine;
pub mod gpu;
pub mod grammar;
pub mod hf_gguf;
pub mod hfquant;
pub mod iq_grids;
pub mod jwt;
pub mod kv;
pub mod media;
pub mod mimo2;
pub mod nemotron_h_ref;
pub mod ngram;
pub mod ops;
pub mod overlap;
pub mod planner;
pub mod ripple_ref;
pub mod safetensors;
pub mod sampler;
pub mod scheduler;
pub mod spec;
pub mod suffix_drafter;
pub mod template;
pub mod tokenizer;
pub mod toolparse;
pub mod w4w8;
pub use tllm_gguf::{self, Gguf as GgufHandle};
