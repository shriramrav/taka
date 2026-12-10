mod execution;
mod ggml;
mod gguf;
mod graph;
mod inference;
mod model;
#[cfg(feature = "profiling")]
mod nvtx;
mod profiling;

use execution::ExecutionResources;
use ggml::GgmlOwned;
use model::chat_template::{ChatTemplate, Message};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    unsafe { entry() }
}

unsafe fn entry() -> anyhow::Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .expect("usage: taka <model.gguf>");

    let mut e_resources = ExecutionResources::new()?;
    let backend = &e_resources.backends[0]; // cuda
    let resources = model::resources::load(Path::new(&path), backend)?;
    let tokenizer = model::tokenizer::Tokenizer::new(resources.gguf.as_ptr())?;

    let prompt = "hello world";
    let template = ChatTemplate::new(resources.gguf.as_ptr())?;
    let rendered = template.render(&[Message {
        role: "user",
        content: prompt,
    }])?;

    println!("prompt: {prompt}");

    let mut ids: Vec<i32> = tokenizer
        .encode(&rendered)?
        .into_iter()
        .map(|id| id as i32)
        .collect();

    let kv_cache_capacity = 4096;
    let model = model::architecture::Model::new(resources, backend, kv_cache_capacity);

    let mut n_past = 0;
    let mut generated = Vec::with_capacity(32);

    for _ in 0..32 {
        let logits = inference::run(&model, &mut e_resources, &ids, n_past)?;

        n_past += ids.len();

        let vocab_size = logits.len() / ids.len();
        let last_logits = &logits[logits.len() - vocab_size..];

        let greedy_token = (0..last_logits.len())
            .max_by(|&a, &b| last_logits[a].total_cmp(&last_logits[b]))
            .unwrap();

        ids.clear();
        ids.push(greedy_token as i32);

        generated.push(greedy_token);
    }

    println!("model: {}", tokenizer.decode(&generated)?);

    Ok(())
}
