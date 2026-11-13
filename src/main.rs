mod ffi;

fn main() {
    unsafe { run() }
}

unsafe fn run() {
    let ctx = ffi::ggml_init(ffi::ggml_init_params {
        mem_size: 1024 * 1024,
        mem_buffer: std::ptr::null_mut(),
        no_alloc: false,
    });
    assert!(!ctx.is_null());

    let a = ffi::ggml_new_tensor_1d(ctx, ffi::ggml_type_GGML_TYPE_F32, 1);
    let b = ffi::ggml_new_tensor_1d(ctx, ffi::ggml_type_GGML_TYPE_F32, 1);
    ffi::ggml_set_f32_1d(a, 0, 1.0);
    ffi::ggml_set_f32_1d(b, 0, 2.0);

    let sum = ffi::ggml_add(ctx, a, b);
    let graph = ffi::ggml_new_graph_custom(ctx, 16, false);
    ffi::ggml_build_forward_expand(graph, sum);
    assert_eq!(
        ffi::ggml_graph_compute_with_ctx(ctx, graph, 1),
        ffi::ggml_status_GGML_STATUS_SUCCESS
    );

    println!("l + 2 = {}", ffi::ggml_get_f32_1d(sum, 0));
    ffi::ggml_free(ctx);
}
