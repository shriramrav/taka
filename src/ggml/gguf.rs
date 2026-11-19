use super::{context::GgmlContext, ffi::*};
use std::{ffi::CString, path::Path};

pub struct GgufContext {
    ptr: *mut gguf_context,
}

impl GgufContext {
    pub unsafe fn open(path: &Path) -> Result<(Self, GgmlContext), String> {
        let filename =
            CString::new(path.to_string_lossy().as_bytes()).map_err(|_| "path contains NUL")?;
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
            return Err(format!("failed to open {}", path.display()));
        }
        if tensor_ctx.is_null() {
            gguf_free(ptr);
            return Err("GGUF did not create a tensor context".into());
        }
        Ok((Self { ptr }, GgmlContext::from_raw(tensor_ctx)))
    }

    pub fn as_ptr(&self) -> *mut gguf_context {
        self.ptr
    }
}

impl Drop for GgufContext {
    fn drop(&mut self) {
        unsafe { gguf_free(self.ptr) }
    }
}
