use super::{ffi::*, GgmlOwned};

pub struct GgmlGraphAllocator {
    ptr: ggml_gallocr_t,
}

impl GgmlOwned for GgmlGraphAllocator {
    type Raw = ggml_gallocr_t;

    unsafe fn from_raw(ptr: Self::Raw) -> Self {
        Self { ptr }
    }

    fn as_ptr(&self) -> Self::Raw {
        self.ptr
    }
}

impl Drop for GgmlGraphAllocator {
    fn drop(&mut self) {
        unsafe { ggml_gallocr_free(self.ptr) }
    }
}
