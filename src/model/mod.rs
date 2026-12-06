pub mod resources;
pub mod architecture;
pub mod tokenizer;
pub mod modules;
pub mod chat_template;
pub mod kv_resources;

use crate::ggml::ffi::{ggml_cgraph, ggml_context};

pub struct ForwardContext {
    pub ctx: *mut ggml_context,
    pub graph: *mut ggml_cgraph,
    pub n_past: usize,
}

pub trait Module<Args, Output> {
    unsafe fn forward(&self, ctx: &ForwardContext, args: Args) -> Output;
}
