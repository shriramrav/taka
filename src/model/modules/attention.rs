
use crate::model::{ForwardContext, Module};
use crate::ggml::ffi::{GGML_ROPE_TYPE_NORMAL, ggml_cont, ggml_context, ggml_diag_mask_inf, ggml_mul_mat, ggml_permute, ggml_reshape_4d, ggml_rope_ext, ggml_scale, ggml_soft_max, ggml_tensor};
use super::kv_cache;

pub struct Attention {
    pub wq: *mut ggml_tensor,
    pub wk: *mut ggml_tensor,
    pub wv: *mut ggml_tensor,
    pub wo: *mut ggml_tensor,
    pub n_heads: i64,
    pub n_kv_heads: i64,
    pub head_dim: i64,
    pub rope_freqs: *mut ggml_tensor,
    pub rope_freq_base: f32,
    pub rope_context: i32,
    pub kv_cache: kv_cache::KvCache,
}
pub struct Args {
    pub hidden_states: *mut ggml_tensor,
    pub positions: *mut ggml_tensor,
}

pub struct Output {
    pub hidden_states: *mut ggml_tensor,
}

impl Module<Args, Output> for Attention {
    unsafe fn forward(&self, fctx: &ForwardContext, args: Args) -> Output {


        let ForwardContext { ctx, .. } = *fctx;
        let Args { hidden_states, positions } = args;

        let mut q = ggml_mul_mat(ctx, self.wq, hidden_states);
        let mut k = ggml_mul_mat(ctx, self.wk, hidden_states);
        let mut v = ggml_mul_mat(ctx, self.wv, hidden_states);

        let n_tokens = (*args.hidden_states).ne[1];

        q = ggml_reshape_4d(
            ctx, q, self.head_dim, self.n_heads, n_tokens, 1
        );

        k = ggml_reshape_4d(
            ctx, k, self.head_dim, self.n_kv_heads, n_tokens, 1
        );

        v = ggml_reshape_4d(
            ctx, v, self.head_dim, self.n_kv_heads, n_tokens, 1
        ); 
            
        q = self.rope(ctx, q, positions);
        k = self.rope(ctx, k, positions);

        let kv_cache::Output { mut k, mut v } = self.kv_cache.forward(
            fctx,
            kv_cache::Args {
                k_entry: k,
                v_entry: v,
            },
        );

        q = ggml_permute(ctx, q, 0, 2, 1, 3); // [head_dim, n_tokens, n_heads, 1]
        k = ggml_permute(ctx, k, 0, 2, 1, 3); // [head_dim, n_total_tokens, n_kv_heads, 1]
        v = ggml_permute(ctx, v, 1, 2, 0, 3); // [n_total_tokens, head_dim, n_kv_heads, 1]
        v = ggml_cont(ctx, v); // TODO: store v in cache ready state

        let mut scores = ggml_mul_mat(ctx, k, q);
        let scale = 1.0 / (self.head_dim as f32).sqrt();

        scores = ggml_scale(ctx, scores, scale);

        scores = ggml_diag_mask_inf(ctx, scores, fctx.n_past as i32);
        scores = ggml_soft_max(ctx, scores);

        v = ggml_mul_mat(ctx, v, scores);

        v = ggml_permute(ctx, v, 0, 2, 1, 3);
        v = ggml_cont(ctx, v);
        v = ggml_reshape_4d(ctx, v, self.head_dim * self.n_heads, n_tokens, 1, 1);

        let output = ggml_mul_mat(ctx, self.wo, v);

        Output {
            hidden_states: output
        }
    }
}

impl Attention {
    unsafe fn rope(
        &self, ctx: *mut ggml_context, tensor: *mut ggml_tensor, positions: *mut ggml_tensor,
    ) -> *mut ggml_tensor {
        ggml_rope_ext(
            ctx,
            tensor,
            positions,
            self.rope_freqs,
            self.head_dim as i32,
            GGML_ROPE_TYPE_NORMAL as i32,
            self.rope_context,
            self.rope_freq_base,
            1.0,
            0.0,
            1.0,
            0.0,
            0.0,
        )
    }
}
