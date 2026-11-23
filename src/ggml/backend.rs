use super::{ffi::*, GgmlOwned};

pub struct GgmlBackend {
    ptr: ggml_backend_t,
}

impl GgmlOwned for GgmlBackend {
    type Raw = ggml_backend_t;

    unsafe fn from_raw(ptr: Self::Raw) -> Self {
        Self { ptr }
    }

    fn as_ptr(&self) -> Self::Raw {
        self.ptr
    }
}

impl Drop for GgmlBackend {
    fn drop(&mut self) {
        unsafe { ggml_backend_free(self.ptr) }
    }
}

pub struct GgmlBackendBuffer {
    ptr: ggml_backend_buffer_t,
}

impl GgmlOwned for GgmlBackendBuffer {
    type Raw = ggml_backend_buffer_t;

    unsafe fn from_raw(ptr: Self::Raw) -> Self {
        Self { ptr }
    }

    fn as_ptr(&self) -> Self::Raw {
        self.ptr
    }
}

impl Drop for GgmlBackendBuffer {
    fn drop(&mut self) {
        unsafe { ggml_backend_buffer_free(self.ptr) }
    }
}
