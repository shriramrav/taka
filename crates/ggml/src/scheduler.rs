use super::{ffi::*, GgmlOwned};

pub struct GgmlScheduler {
    ptr: ggml_backend_sched_t,
}

impl GgmlOwned for GgmlScheduler {
    type Raw = ggml_backend_sched_t;

    unsafe fn from_raw(ptr: Self::Raw) -> Self {
        Self { ptr }
    }

    fn as_ptr(&self) -> Self::Raw {
        self.ptr
    }
}

impl Drop for GgmlScheduler {
    fn drop(&mut self) {
        unsafe { ggml_backend_sched_free(self.ptr) }
    }
}
