use crate::model::{ForwardContext, Module};
use crate::ggml::ffi::{ggml_get_rows, ggml_tensor};

pub struct Embedding {
    pub weight: *mut ggml_tensor,
}

pub struct Args {
    pub token_ids: *mut ggml_tensor,
}

pub struct Output {
    pub hidden_states: *mut ggml_tensor,
}

impl Module<Args, Output> for Embedding {
    unsafe fn forward(&self, ctx: &ForwardContext, args: Args) -> Output {
        Output {
            hidden_states: ggml_get_rows(ctx.ctx, self.weight, args.token_ids),
        }
    }
}
