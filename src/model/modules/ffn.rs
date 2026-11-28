use crate::model::{ForwardContext, Module};
use crate::ggml::ffi::{
    ggml_tensor,
    ggml_mul_mat,
    ggml_silu,
    ggml_mul,
};

pub struct Ffn {
    pub w_gate: *mut ggml_tensor,
    pub w_up: *mut ggml_tensor,
    pub w_down: *mut ggml_tensor,
}

pub struct Args {
    pub hidden_states: *mut ggml_tensor,
}

pub struct Output {
    pub hidden_states: *mut ggml_tensor,
}

impl Module<Args, Output> for Ffn {
    unsafe fn forward(&self, ctx: &ForwardContext, args: Args) -> Output {

        let ctx = ctx.ctx;
        let Args { hidden_states } = args;

        let mut gate = ggml_mul_mat(ctx, self.w_gate, hidden_states);
        let up = ggml_mul_mat(ctx, self.w_up, hidden_states);

        gate = ggml_silu(ctx, gate);

        let hidden_states = ggml_mul(ctx, gate, up);
        let hidden_states = ggml_mul_mat(ctx, self.w_down, hidden_states);

        Output {
            hidden_states
        }
    }
}