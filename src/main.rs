mod ggml;
mod gguf;
mod graph;
mod inference;
mod model;

use std::path::Path;
use ggml::GgmlOwned;

fn main() -> anyhow::Result<()> {
    unsafe { entry() }
}

unsafe fn entry() -> anyhow::Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .expect("usage: taka <model.gguf>");

    let resources = model::resources::load(Path::new(&path))?;
    let tokenizer = model::tokenizer::Tokenizer::new(resources.gguf.as_ptr())?;

    let ids: Vec<i32> = tokenizer.encode("hello world")?
        .into_iter()
        .map(|id| id as i32)
        .collect();

    let model = model::architecture::Model::new(resources);
    let logits = inference::run(&model, &ids)?;

    println!("logits: {}", logits.len());

    Ok(())
}


