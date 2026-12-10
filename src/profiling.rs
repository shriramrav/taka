#[cfg(feature = "profiling")]
mod imp {
    use std::{
        cell::RefCell,
        collections::HashSet,
        ffi::{c_void, CStr},
        ptr::null_mut,
    };

    use crate::{
        ggml::ffi::{ggml_backend_sched, ggml_backend_sched_set_eval_callback, ggml_tensor},
        nvtx::ffi::{nvtxRangeEnd, nvtxRangeId_t, nvtxRangeStartA},
    };

    struct Region {
        name: &'static CStr,
        inputs: HashSet<*mut ggml_tensor>,
        outputs: HashSet<*mut ggml_tensor>,
        range_id: Option<nvtxRangeId_t>,
    }

    struct ProfilingGuard {
        sched: *mut ggml_backend_sched,
        regions: Vec<Region>,
    }

    thread_local! {
        static REGIONS: RefCell<Vec<Region>> = const { RefCell::new(Vec::new()) };
    }

    impl Drop for ProfilingGuard {
        fn drop(&mut self) {
            unsafe {
                ggml_backend_sched_set_eval_callback(self.sched, None, null_mut());

                for region in self.regions.iter_mut() {
                    if let Some(id) = region.range_id.take() {
                        nvtxRangeEnd(id);
                    }
                }
            }
        }
    }

    pub fn register(
        name: &'static CStr,
        inputs: &[*mut ggml_tensor],
        outputs: &[*mut ggml_tensor],
    ) {
        REGIONS.with(|regions| {
            regions.borrow_mut().push(Region {
                name,
                inputs: inputs.iter().copied().collect(),
                outputs: outputs.iter().copied().collect(),
                range_id: None,
            });
        });
    }

    pub unsafe fn with_scheduler<T>(sched: *mut ggml_backend_sched, run: impl FnOnce() -> T) -> T {
        let regions = REGIONS.with(|regions| regions.take());

        if regions.is_empty() {
            return run();
        }

        let mut scope = ProfilingGuard { sched, regions };
        let data = &mut scope.regions as *mut Vec<Region>;

        ggml_backend_sched_set_eval_callback(sched, Some(callback), data.cast());

        run()
    }

    unsafe extern "C" fn callback(tensor: *mut ggml_tensor, ask: bool, data: *mut c_void) -> bool {
        let regions = &mut *data.cast::<Vec<Region>>();

        if ask {
            return regions
                .iter()
                .any(|region| region.inputs.contains(&tensor) || region.outputs.contains(&tensor));
        }

        for region in regions.iter_mut() {
            if region.outputs.remove(&tensor) && region.outputs.is_empty() {
                if let Some(id) = region.range_id.take() {
                    nvtxRangeEnd(id);
                }
            }
        }

        for region in regions.iter_mut() {
            if region.inputs.remove(&tensor)
                && region.inputs.is_empty()
                && !region.outputs.is_empty()
            {
                region.range_id = Some(nvtxRangeStartA(region.name.as_ptr()));
            }
        }

        true
    }
}

#[cfg(not(feature = "profiling"))]
mod imp {
    use std::ffi::CStr;

    use crate::ggml::ffi::{ggml_backend_sched, ggml_tensor};

    #[inline]
    pub fn register(
        _name: &'static CStr,
        _inputs: &[*mut ggml_tensor],
        _outputs: &[*mut ggml_tensor],
    ) {
    }

    #[inline]
    pub unsafe fn with_scheduler<T>(_sched: *mut ggml_backend_sched, run: impl FnOnce() -> T) -> T {
        run()
    }
}

pub use imp::{register, with_scheduler};
