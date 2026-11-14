use crate::ffi::*;
use std::{
    ffi::{CStr, CString},
    path::Path,
};

pub struct GgufContext {
    ptr: *mut gguf_context,
}

impl GgufContext {
    pub unsafe fn open(path: &Path) -> Result<Self, String> {

        let filename = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| "path contains NUL")?;

        let ctx_ptr = gguf_init_from_file(
            filename.as_ptr(),
            gguf_init_params {
                no_alloc: true,
                ctx: std::ptr::null_mut(),
            },
        );

        if ctx_ptr.is_null() {
            return Err(format!("failed to open {}", path.display()));
        }

        Ok(Self { ptr: ctx_ptr })
    }
}

impl Drop for GgufContext {
    fn drop(&mut self) {
        unsafe { gguf_free(self.ptr) };
    }
}

pub unsafe fn dump(ctx: &GgufContext) -> Result<(), String> {

    println!("GGUF version: {}", gguf_get_version(ctx.ptr));

    dump_metadata(ctx);
    dump_tensor_info(ctx);

    Ok(())
}

#[allow(non_upper_case_globals)]
unsafe fn dump_metadata(ctx: &GgufContext) {

    println!("\nMetadata:");

    for id in 0..gguf_get_n_kv(ctx.ptr) {
        let key = CStr::from_ptr(gguf_get_key(ctx.ptr, id))
            .to_string_lossy();

        let value = match gguf_get_kv_type(ctx.ptr, id) {
            gguf_type_GGUF_TYPE_UINT8 => gguf_get_val_u8(ctx.ptr, id).to_string(),
            gguf_type_GGUF_TYPE_UINT16 => gguf_get_val_u16(ctx.ptr, id).to_string(),
            gguf_type_GGUF_TYPE_UINT32 => gguf_get_val_u32(ctx.ptr, id).to_string(),
            gguf_type_GGUF_TYPE_UINT64 => gguf_get_val_u64(ctx.ptr, id).to_string(),
            gguf_type_GGUF_TYPE_INT8 => gguf_get_val_i8(ctx.ptr, id).to_string(),
            gguf_type_GGUF_TYPE_INT16 => gguf_get_val_i16(ctx.ptr, id).to_string(),
            gguf_type_GGUF_TYPE_INT32 => gguf_get_val_i32(ctx.ptr, id).to_string(),
            gguf_type_GGUF_TYPE_INT64 => gguf_get_val_i64(ctx.ptr, id).to_string(),
            gguf_type_GGUF_TYPE_FLOAT32 => gguf_get_val_f32(ctx.ptr, id).to_string(),
            gguf_type_GGUF_TYPE_FLOAT64 => gguf_get_val_f64(ctx.ptr, id).to_string(),
            gguf_type_GGUF_TYPE_BOOL => gguf_get_val_bool(ctx.ptr, id).to_string(),
            gguf_type_GGUF_TYPE_STRING => CStr::from_ptr(gguf_get_val_str(ctx.ptr, id))
                .to_string_lossy()
                .into_owned(),
            gguf_type_GGUF_TYPE_ARRAY => {
                let arr_type = gguf_get_arr_type(ctx.ptr, id);
                let type_name = CStr::from_ptr(gguf_type_name(arr_type))
                    .to_string_lossy();

                format!("array<{type_name}>[{}]", gguf_get_arr_n(ctx.ptr, id))
            }
            _ => panic!("Unsupported GGUF metadata type"),
        };

        println!("  {key}: {value}");
    }
}


unsafe fn dump_tensor_info(ctx: &GgufContext) {

    println!("\nTensors ({}):", gguf_get_n_tensors(ctx.ptr));

    for id in 0..gguf_get_n_tensors(ctx.ptr) {
        let tensor_name = CStr::from_ptr(gguf_get_tensor_name(ctx.ptr, id))
            .to_string_lossy();

        let tensor_type = CStr::from_ptr(
            ggml_type_name(gguf_get_tensor_type(ctx.ptr, id))
        )
            .to_string_lossy();

        let dims = std::slice::from_raw_parts(
            gguf_get_tensor_ne(ctx.ptr, id),
            GGML_MAX_DIMS as usize,
        );

        let size = gguf_get_tensor_size(ctx.ptr, id);
        let offset = gguf_get_tensor_offset(ctx.ptr, id);

        println!(
            "  {tensor_name}: {dims:?}, {tensor_type}, {size} bytes, offset {offset}"
        );
    }
}