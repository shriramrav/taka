use std::{
    ffi::{CStr, CString, NulError},
    path::{Path, PathBuf},
};

use crate::ggml::{context::GgmlContext, ffi::*, gguf::GgufContext, GgmlOwned};

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("GGUF path contains a NUL byte")]
    Path(#[from] NulError),
    #[error("failed to open GGUF file {0}")]
    Open(PathBuf),
    #[error("GGUF did not create a tensor context")]
    TensorContext,
}

pub unsafe fn open(path: &Path) -> Result<(GgufContext, GgmlContext), GgufError> {
    let filename = CString::new(path.to_string_lossy().as_bytes())?;
    let mut tensor_ctx = std::ptr::null_mut();
    let ptr = gguf_init_from_file(
        filename.as_ptr(),
        gguf_init_params {
            no_alloc: true,
            ctx: &mut tensor_ctx,
        },
    );
    if ptr.is_null() {
        if !tensor_ctx.is_null() {
            ggml_free(tensor_ctx);
        }
        return Err(GgufError::Open(path.to_path_buf()));
    }
    if tensor_ctx.is_null() {
        gguf_free(ptr);
        return Err(GgufError::TensorContext);
    }
    Ok((
        GgufContext::from_raw(ptr),
        GgmlContext::from_raw(tensor_ctx),
    ))
}

pub unsafe fn dump(ctx: &GgufContext) -> Result<(), String> {
    println!("GGUF version: {}", gguf_get_version(ctx.as_ptr()));

    dump_metadata(ctx);
    dump_tensor_info(ctx);

    Ok(())
}

#[allow(non_upper_case_globals)]
unsafe fn dump_metadata(ctx: &GgufContext) {
    println!("\nMetadata:");

    for id in 0..gguf_get_n_kv(ctx.as_ptr()) {
        let key = CStr::from_ptr(gguf_get_key(ctx.as_ptr(), id)).to_string_lossy();

        let value = match gguf_get_kv_type(ctx.as_ptr(), id) {
            gguf_type_GGUF_TYPE_UINT8 => gguf_get_val_u8(ctx.as_ptr(), id).to_string(),
            gguf_type_GGUF_TYPE_UINT16 => gguf_get_val_u16(ctx.as_ptr(), id).to_string(),
            gguf_type_GGUF_TYPE_UINT32 => gguf_get_val_u32(ctx.as_ptr(), id).to_string(),
            gguf_type_GGUF_TYPE_UINT64 => gguf_get_val_u64(ctx.as_ptr(), id).to_string(),
            gguf_type_GGUF_TYPE_INT8 => gguf_get_val_i8(ctx.as_ptr(), id).to_string(),
            gguf_type_GGUF_TYPE_INT16 => gguf_get_val_i16(ctx.as_ptr(), id).to_string(),
            gguf_type_GGUF_TYPE_INT32 => gguf_get_val_i32(ctx.as_ptr(), id).to_string(),
            gguf_type_GGUF_TYPE_INT64 => gguf_get_val_i64(ctx.as_ptr(), id).to_string(),
            gguf_type_GGUF_TYPE_FLOAT32 => gguf_get_val_f32(ctx.as_ptr(), id).to_string(),
            gguf_type_GGUF_TYPE_FLOAT64 => gguf_get_val_f64(ctx.as_ptr(), id).to_string(),
            gguf_type_GGUF_TYPE_BOOL => gguf_get_val_bool(ctx.as_ptr(), id).to_string(),
            gguf_type_GGUF_TYPE_STRING => CStr::from_ptr(gguf_get_val_str(ctx.as_ptr(), id))
                .to_string_lossy()
                .into_owned(),
            gguf_type_GGUF_TYPE_ARRAY => {
                let arr_type = gguf_get_arr_type(ctx.as_ptr(), id);
                let type_name = CStr::from_ptr(gguf_type_name(arr_type)).to_string_lossy();

                format!("array<{type_name}>[{}]", gguf_get_arr_n(ctx.as_ptr(), id))
            }
            _ => panic!("Unsupported GGUF metadata type"),
        };

        println!("  {key}: {value}");
    }
}

unsafe fn dump_tensor_info(ctx: &GgufContext) {
    println!("\nTensors ({}):", gguf_get_n_tensors(ctx.as_ptr()));

    for id in 0..gguf_get_n_tensors(ctx.as_ptr()) {
        let tensor_name = CStr::from_ptr(gguf_get_tensor_name(ctx.as_ptr(), id)).to_string_lossy();

        let tensor_type = CStr::from_ptr(ggml_type_name(gguf_get_tensor_type(ctx.as_ptr(), id)))
            .to_string_lossy();

        let dims = std::slice::from_raw_parts(
            gguf_get_tensor_ne(ctx.as_ptr(), id),
            GGML_MAX_DIMS as usize,
        );

        let size = gguf_get_tensor_size(ctx.as_ptr(), id);
        let offset = gguf_get_tensor_offset(ctx.as_ptr(), id);

        println!("  {tensor_name}: {dims:?}, {tensor_type}, {size} bytes, offset {offset}");
    }
}
