use std::mem::size_of_val;

use crate::{
    ggml::{ffi::*, GgmlOwned},
    graph,
    model::{
        architecture::{Args, Model},
        ForwardContext, Module,
    },
};

pub type Result<T> = std::result::Result<T, InferenceError>;

#[derive(Debug, thiserror::Error)]
pub enum InferenceError {
    #[error("expected at least one token")]
    EmptyInput,
    #[error(transparent)]
    Graph(#[from] graph::GraphError),
    #[error("graph computation failed with status {0:?}")]
    Compute(ggml_status),
}

pub unsafe fn run(
    model: &Model,
    ids: &[i32],
    n_past: usize,
) -> Result<Vec<f32>> {
    if ids.is_empty() {
        return Err(InferenceError::EmptyInput);
    }

    let capacity = 4096;
    let context = graph::init(capacity)?;
    let ctx = context.as_ptr();

    let graph = ggml_new_graph_custom(ctx, capacity, false);

    let token_ids = ggml_new_tensor_1d(ctx, ggml_type_GGML_TYPE_I32, ids.len() as i64);
    let positions = ggml_new_tensor_1d(ctx, ggml_type_GGML_TYPE_I32, ids.len() as i64);

    ggml_set_input(token_ids);
    ggml_set_input(positions);

    let output = model
        .forward(
            &ForwardContext {
                ctx,
                graph,
                n_past,
            },
            Args {
                token_ids,
                positions,
            },
        )
        .logits;

    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);

    let backend = model.resources.backend.as_ptr();
    let _allocator = graph::allocate(backend, graph)?;

    ggml_backend_tensor_set(token_ids, ids.as_ptr().cast(), 0, size_of_val(ids));

    let position_ids: Vec<i32> =
        (n_past as i32..(n_past + ids.len()) as i32).collect();

    ggml_backend_tensor_set(
        positions,
        position_ids.as_ptr().cast(),
        0,
        size_of_val(position_ids.as_slice()),
    );

    let status = ggml_backend_graph_compute(backend, graph);

    if status != ggml_status_GGML_STATUS_SUCCESS {
        return Err(InferenceError::Compute(status));
    }

    let mut values = vec![0_f32; ggml_nelements(output) as usize];
    let bytes = size_of_val(values.as_slice());

    ggml_backend_tensor_get(output, values.as_mut_ptr().cast(), 0, bytes);

    Ok(values)
}