use std::ptr::null_mut;

use crate::ggml::{
    context::GgmlContext,
    graph::GgmlGraphAllocator,
    ffi::*,
    GgmlOwned,
};

pub type Result<T> = std::result::Result<T, GraphError>;

#[derive(Debug, thiserror::Error)]
pub enum GraphError {
    #[error("failed to initialize graph context")]
    ContextInit,
    #[error("failed to create graph allocator")]
    AllocatorInit,
    #[error("failed to allocate graph")]
    Allocation,
}

pub unsafe fn init(capacity: usize) -> Result<GgmlContext> {

    let ctx = ggml_init(ggml_init_params {
        mem_size: capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false),
        mem_buffer: null_mut(),
        no_alloc: true,
    });

    if ctx.is_null() {
        return Err(GraphError::ContextInit);
    }

    Ok(GgmlContext::from_raw(ctx))
}

pub unsafe fn allocate(backend: ggml_backend_t, graph: *mut ggml_cgraph) -> Result<GgmlGraphAllocator> {

    let buffer_type = ggml_backend_get_default_buffer_type(backend);

    let allocator = ggml_gallocr_new(buffer_type);

    if allocator.is_null() {
        return Err(GraphError::AllocatorInit);
    }

    let allocator = GgmlGraphAllocator::from_raw(allocator);

    if !ggml_gallocr_alloc_graph(allocator.as_ptr(), graph) {
        return Err(GraphError::Allocation);
    }

    Ok(allocator)
}

