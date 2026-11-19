use super::ffi::*;

pub struct GgmlContext {
    ptr: *mut ggml_context,
}

impl GgmlContext {
    pub unsafe fn from_raw(ptr: *mut ggml_context) -> Self {
        assert!(!ptr.is_null());
        Self { ptr }
    }

    #[allow(dead_code)]
    pub fn as_ptr(&self) -> *mut ggml_context {
        self.ptr
    }
}

impl Drop for GgmlContext {
    fn drop(&mut self) {
        unsafe { ggml_free(self.ptr) }
    }
}
