use crate::model::modules::attention::{self, Attention};
use crate::model::modules::ffn::{self, Ffn};
use crate::model::modules::rms_norm::{self, *};
use crate::model::{ForwardContext, Module};
use crate::ggml::ffi::{GGML_ROPE_TYPE_NORMAL, ggml_add, ggml_cont, ggml_context, ggml_diag_mask_inf, ggml_get_tensor, ggml_mul, ggml_mul_mat, ggml_permute, ggml_reshape_4d, ggml_rms_norm, ggml_rope_ext, ggml_scale, ggml_soft_max, ggml_tensor};


pub struct Block {
    pub attn_norm: rms_norm::RmsNorm,
    pub attention: attention::Attention,
    pub ffn_norm: rms_norm::RmsNorm,
    pub ffn: Ffn,
}


pub struct Args {
    pub hidden_states: *mut ggml_tensor,
    pub positions: *mut ggml_tensor,
}

pub struct Output {
    pub hidden_states: *mut ggml_tensor,
}

impl Module<Args, Output> for Block {
    unsafe fn forward(&self, ctx: &ForwardContext, args: Args) -> Output {
        let Args { hidden_states, positions } = args;

        let normalized = self.attn_norm.forward(
            ctx,
            rms_norm::Args { hidden_states },
        ).hidden_states;

        let attended = self.attention.forward(
            ctx,
            attention::Args {
                hidden_states: normalized,
                positions,
            },
        ).hidden_states;

        let hidden_states = ggml_add(ctx.ctx, hidden_states, attended);

        let normalized = self.ffn_norm.forward(
            ctx,
            rms_norm::Args { hidden_states },
        ).hidden_states;

        let transformed = self.ffn.forward(
            ctx,
            ffn::Args {
                hidden_states: normalized,
            },
        ).hidden_states;

        let hidden_states = ggml_add(ctx.ctx, hidden_states, transformed);

        Output { hidden_states }
    }
}