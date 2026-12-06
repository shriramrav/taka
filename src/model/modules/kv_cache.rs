use crate::ggml::ffi::*;

use super::super::{ForwardContext, Module};

pub struct KvCache {
    pub k: *mut ggml_tensor,
    pub v: *mut ggml_tensor,
}

pub struct Args {
    pub k_entry: *mut ggml_tensor,
    pub v_entry: *mut ggml_tensor,
}

pub struct Output {
    pub k: *mut ggml_tensor,
    pub v: *mut ggml_tensor,
}

impl Module<Args, Output> for KvCache {
    unsafe fn forward(&self, ctx: &ForwardContext, args: Args) -> Output {
        let Args { k_entry, v_entry } = args;

        let n_tokens_to_cache = (*k_entry).ne[2];

        let k_dst = ggml_view_3d(
            ctx.ctx,
            self.k,
            (*self.k).ne[0],
            (*self.k).ne[1],
            n_tokens_to_cache,
            (*self.k).nb[1],
            (*self.k).nb[2],
            ctx.n_past * (*self.k).nb[2],
        );

        let v_dst = ggml_view_3d(
            ctx.ctx,
            self.v,
            (*self.v).ne[0],
            (*self.v).ne[1],
            n_tokens_to_cache,
            (*self.v).nb[1],
            (*self.v).nb[2],
            ctx.n_past * (*self.v).nb[2],
        );

        let k = ggml_cpy(ctx.ctx, k_entry, k_dst);
        let v = ggml_cpy(ctx.ctx, v_entry, v_dst);

        ggml_build_forward_expand(ctx.graph, k);
        ggml_build_forward_expand(ctx.graph, v);

        let len = ctx.n_past as i64 + n_tokens_to_cache;

        let k = ggml_view_3d(
            ctx.ctx,
            self.k,
            (*self.k).ne[0],
            (*self.k).ne[1],
            len,
            (*self.k).nb[1],
            (*self.k).nb[2],
            0,
        );

        let v = ggml_view_3d(
            ctx.ctx,
            self.v,
            (*self.v).ne[0],
            (*self.v).ne[1],
            len,
            (*self.v).nb[1],
            (*self.v).nb[2],
            0,
        );

        Output { k, v }
    }
}