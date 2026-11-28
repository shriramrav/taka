use crate::model::{ForwardContext, Module};
use crate::ggml::ffi::{
    ggml_tensor,
    ggml_mul_mat,
};

pub struct LmHead {
    pub weight: *mut ggml_tensor,
}

pub struct Args {
    pub hidden_states: *mut ggml_tensor,
}

pub struct Output {
    pub logits: *mut ggml_tensor,
}

impl Module<Args, Output> for LmHead {
    unsafe fn forward(&self, ctx: &ForwardContext, args: Args) -> Output {
        let ctx = ctx.ctx;
        let Args { hidden_states } = args;

        let logits = ggml_mul_mat(ctx, self.weight, hidden_states);

        println!("Logits shape: {:?}", (*logits).ne);

        Output { logits }
    }
}


