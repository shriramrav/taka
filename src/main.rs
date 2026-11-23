mod ggml;
mod gguf;
mod model;

use std::path::Path;

fn main() -> model::Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .expect("usage: taka <model.gguf>");
    let _model = unsafe { model::Model::init(Path::new(&path)) }?;
    println!("Model loaded");
    Ok(())
}
