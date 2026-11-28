pub mod resources;
pub mod architecture;
pub mod tokenizer;
pub mod modules;
pub mod chat_template;

use crate::ggml::ffi::ggml_context;

pub struct ForwardContext {
    pub ctx: *mut ggml_context,
}

pub trait Module<Args, Output> {
    unsafe fn forward(&self, ctx: &ForwardContext, args: Args) -> Output;
}
