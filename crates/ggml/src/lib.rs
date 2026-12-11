#[allow(dead_code)]
pub mod backend;
pub mod context;
pub mod ffi;
pub mod gguf;
pub mod graph;
pub mod scheduler;

#[allow(drop_bounds)]
pub trait GgmlOwned: Drop {
    type Raw;

    unsafe fn from_raw(ptr: Self::Raw) -> Self;
    fn as_ptr(&self) -> Self::Raw;
}
