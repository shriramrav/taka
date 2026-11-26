mod ggml;
mod gguf;
mod model;

use std::path::Path;

fn main() -> model::tokenizer::Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .expect("usage: taka <model.gguf>");
    let (gguf, _tensors) = unsafe { gguf::open(Path::new(&path)) }?;
    let tokenizer = unsafe { model::tokenizer::Tokenizer::new(ggml::GgmlOwned::as_ptr(&gguf)) }?;

    let tokens = tokenizer.encode("hello world")?;
    let prompt = tokenizer.decode(&tokens)?;

    println!("{:?}", prompt);

    Ok(())
}
