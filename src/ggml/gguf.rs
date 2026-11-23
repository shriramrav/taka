use super::{ffi::*, GgmlOwned};

pub struct GgufContext {
    ptr: *mut gguf_context,
}

impl GgmlOwned for GgufContext {
    type Raw = *mut gguf_context;

    unsafe fn from_raw(ptr: Self::Raw) -> Self {
        Self { ptr }
    }

    fn as_ptr(&self) -> Self::Raw {
        self.ptr
    }
}

impl Drop for GgufContext {
    fn drop(&mut self) {
        unsafe { gguf_free(self.ptr) }
    }
}
