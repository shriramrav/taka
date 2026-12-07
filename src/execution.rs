use std::ptr::null_mut;

use crate::ggml::{backend::GgmlBackend, ffi::*, scheduler::GgmlScheduler, GgmlOwned};

pub type Result<T> = std::result::Result<T, ExecutionError>;

#[derive(Debug, thiserror::Error)]
pub enum ExecutionError {
    #[error("failed to initialize CUDA device 0")]
    CudaBackendInit,
    #[error("failed to initialize scheduler CPU backend")]
    CpuBackendInit,
    #[error("failed to initialize graph scheduler")]
    SchedulerInit,
}

pub struct ExecutionResources {
    pub scheduler: GgmlScheduler,
    pub backends: [GgmlBackend; 2],
}

impl ExecutionResources {
    pub unsafe fn new() -> Result<Self> {
        let cuda = ggml_backend_cuda_init(0);
        if cuda.is_null() {
            return Err(ExecutionError::CudaBackendInit);
        }
        let cuda = GgmlBackend::from_raw(cuda);

        let cpu = ggml_backend_cpu_init();
        if cpu.is_null() {
            return Err(ExecutionError::CpuBackendInit);
        }
        let backends = [cuda, GgmlBackend::from_raw(cpu)];
        let mut ptrs = backends.each_ref().map(GgmlOwned::as_ptr);
        let sched = ggml_backend_sched_new(
            ptrs.as_mut_ptr(),
            null_mut(),
            ptrs.len() as i32,
            4096,
            false,
            false,
        );
        if sched.is_null() {
            return Err(ExecutionError::SchedulerInit);
        }

        Ok(Self {
            scheduler: GgmlScheduler::from_raw(sched),
            backends,
        })
    }
}
