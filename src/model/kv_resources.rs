use std::ptr::null_mut;

use ggml::{
    backend::{GgmlBackend, GgmlBackendBuffer},
    context::GgmlContext,
    ffi::*,
    GgmlOwned,
};

use crate::model::modules::kv_cache::KvCache;

pub struct KvResources {
    pub buffer: GgmlBackendBuffer,
    pub tensors: GgmlContext,
}

pub unsafe fn allocate(
    backend: &GgmlBackend,
    n_blocks: usize,
    head_dim: i64,
    n_kv_heads: i64,
    capacity: i64,
) -> (KvResources, Vec<KvCache>) {

    let params = ggml_init_params {
        mem_size: 2 * n_blocks * ggml_tensor_overhead(),
        mem_buffer: null_mut(),
        no_alloc: true,
    };

    let ctx = ggml_init(params);
    assert!(!ctx.is_null());

    let tensors = GgmlContext::from_raw(ctx);
    let mut kv_caches = Vec::with_capacity(n_blocks);

    for _ in 0..n_blocks {
        let k = ggml_new_tensor_3d(
            ctx,
            ggml_type_GGML_TYPE_F32,
            head_dim,
            n_kv_heads,
            capacity,
        );

        let v = ggml_new_tensor_3d(
            ctx,
            ggml_type_GGML_TYPE_F32,
            head_dim,
            n_kv_heads,
            capacity,
        );

        kv_caches.push(KvCache { k, v });
    }

    let buffer = ggml_backend_alloc_ctx_tensors(ctx, backend.as_ptr());
    assert!(!buffer.is_null());

    let resources = KvResources {
        buffer: GgmlBackendBuffer::from_raw(buffer),
        tensors,
    };

    (resources, kv_caches)
}
