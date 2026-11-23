use super::{ffi::*, GgmlOwned};

pub struct GgmlContext {
    ptr: *mut ggml_context,
}

impl GgmlOwned for GgmlContext {
    type Raw = *mut ggml_context;

    unsafe fn from_raw(ptr: Self::Raw) -> Self {
        assert!(!ptr.is_null());
        Self { ptr }
    }

    fn as_ptr(&self) -> Self::Raw {
        self.ptr
    }
}

impl Drop for GgmlContext {
    fn drop(&mut self) {
        unsafe { ggml_free(self.ptr) }
    }
}
