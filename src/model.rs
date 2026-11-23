use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
};

use crate::ggml::{
    backend::{GgmlBackend, GgmlBackendBuffer},
    context::GgmlContext,
    ffi::*,
    GgmlOwned,
};

use std::cmp::min;

use crate::gguf;

pub type Result<T> = std::result::Result<T, ModelError>;

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error(transparent)]
    Gguf(#[from] gguf::GgufError),
    #[error("failed to read model weights: {0}")]
    Io(#[from] io::Error),
    #[error("failed to initialize CUDA device {0}")]
    CudaBackendInit(i32),
    #[error("failed to allocate the model weight buffer")]
    BufferAllocation,
    #[error("failed to allocate a model tensor")]
    TensorAllocation,
}

pub struct Model {
    buffer: GgmlBackendBuffer,
    tensors: GgmlContext,
    backend: GgmlBackend,
}

impl Model {
    pub unsafe fn init(path: &Path) -> Result<Self> {
        let (gguf, weight_ctx) = gguf::open(path)?;

        let backend = ggml_backend_cuda_init(0);
        if backend.is_null() {
            return Err(ModelError::CudaBackendInit(0));
        }
        let backend = GgmlBackend::from_raw(backend);

        let buffer_type = ggml_backend_cuda_buffer_type(0);
        let alignment = ggml_backend_buft_get_alignment(buffer_type);

        let mut total_size: usize = 0;

        for id in 0..gguf_get_n_tensors(gguf.as_ptr()) {
            let name = gguf_get_tensor_name(gguf.as_ptr(), id);

            let tensor_size = ggml_backend_buft_get_alloc_size(
                buffer_type,
                ggml_get_tensor(weight_ctx.as_ptr(), name),
            );

            total_size += tensor_size;

            if (tensor_size % alignment > 0) {
                total_size += alignment - (tensor_size % alignment);
            }
        }

        let buffer = ggml_backend_buft_alloc_buffer(buffer_type, total_size);

        if buffer.is_null() {
            return Err(ModelError::BufferAllocation);
        }

        let buffer = GgmlBackendBuffer::from_raw(buffer);
        let mut allocator = ggml_tallocr_new(buffer.as_ptr());

        for id in 0..gguf_get_n_tensors(gguf.as_ptr()) {
            let name = gguf_get_tensor_name(gguf.as_ptr(), id);
            let tensor = ggml_get_tensor(weight_ctx.as_ptr(), name);

            if ggml_tallocr_alloc(&mut allocator, tensor) != ggml_status_GGML_STATUS_SUCCESS {
                return Err(ModelError::TensorAllocation);
            }
        }

        let mut file = File::open(path)?;
        let data_section_offset = gguf_get_data_offset(gguf.as_ptr());
        let mut staging = vec![0u8; 1024 * 1024];

        for id in 0..gguf_get_n_tensors(gguf.as_ptr()) {
            let name = gguf_get_tensor_name(gguf.as_ptr(), id);
            let tensor = ggml_get_tensor(weight_ctx.as_ptr(), name);

            let size = gguf_get_tensor_size(gguf.as_ptr(), id);

            let tensor_offset = gguf_get_tensor_offset(gguf.as_ptr(), id);

            let offset = data_section_offset + tensor_offset;

            file.seek(SeekFrom::Start(offset as u64))?;

            for start in (0..size).step_by(staging.len()) {
                let len = min(size - start, staging.len());

                file.read_exact(&mut staging[..len])?;

                ggml_backend_tensor_set(tensor, staging.as_ptr().cast(), start, len);
            }
        }

        Ok(Self {
            buffer,
            tensors: weight_ctx,
            backend,
        })
    }
}
