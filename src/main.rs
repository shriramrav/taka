mod ggml;
mod gguf;

fn main() {
    unsafe { run() }
}

unsafe fn run() {
    let path = std::env::args_os().nth(1).expect("missing GGUF file path");
    let (ctx, _tensor_ctx) = ggml::gguf::GgufContext::open(std::path::Path::new(&path)).unwrap();
    gguf::dump(&ctx).unwrap();
}
