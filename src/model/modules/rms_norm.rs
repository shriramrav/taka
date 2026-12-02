use crate::model::{ForwardContext, Module};
use crate::ggml::ffi::{ggml_mul, ggml_rms_norm, ggml_tensor};

pub struct RmsNorm {
    pub weight: *mut ggml_tensor,
    pub eps: f32,
}

pub struct Args {
    pub hidden_states: *mut ggml_tensor,
}

pub struct Output {
    pub hidden_states: *mut ggml_tensor,
}

impl Module<Args, Output> for RmsNorm {
    unsafe fn forward(&self, ctx: &ForwardContext, args: Args) -> Output {

        let normalized = ggml_rms_norm(ctx.ctx, args.hidden_states, self.eps);
        let output = ggml_mul(ctx.ctx, normalized, self.weight);

        Output {
            hidden_states: output
        }
    }
}
