mod ggml;
mod gguf;
mod graph;
mod inference;
mod model;

use std::path::Path;

fn main() -> anyhow::Result<()> {
    unsafe { entry() }
}

unsafe fn entry() -> anyhow::Result<()> {

    let path = std::env::args_os()
        .nth(1)
        .expect("usage: taka <model.gguf>");
    let (gguf, _tensors) = gguf::open(Path::new(&path))?;
    let tokenizer = model::tokenizer::Tokenizer::new(ggml::GgmlOwned::as_ptr(&gguf))?;

    let tokens = tokenizer.encode("hello world")?;
    let ids = tokens
        .into_iter()
        .map(i32::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    let resources = model::resources::load(Path::new(&path))?;
    let model = model::architecture::Model::new(resources);
    let values = inference::run(&model, &ids)?;

    println!("Embedded {} tokens into {} values", ids.len(), values.len());

    Ok(())
}
