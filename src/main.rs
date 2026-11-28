mod ggml;
mod gguf;
mod graph;
mod inference;
mod model;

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

    let resources = model::resources::load(Path::new(&path))?;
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

    let model = model::architecture::Model::new(resources);

    let mut generated = Vec::with_capacity(32);
    for _ in 0..32 {

        let logits = inference::run(&model, &ids)?;
        let vocab_size = logits.len() / ids.len();
        let last_logits = &logits[logits.len() - vocab_size..];

        let greedy_token = (0..last_logits.len())
            .max_by(|&a, &b| last_logits[a].total_cmp(&last_logits[b]))
            .unwrap();

        ids.push(greedy_token as i32);
        generated.push(greedy_token);

    }

    println!("model: {}", tokenizer.decode(&generated)?);

    Ok(())
}
