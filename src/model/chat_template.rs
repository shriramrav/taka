use std::ffi::CStr;

use minijinja::{Environment, value::Serde};
use serde::Serialize;

use crate::ggml::ffi::*;

#[derive(Serialize)]
pub struct Message<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

#[derive(Serialize)]
struct TemplateContext<'a> {
    bos_token: &'a str,
    add_generation_prompt: bool,
    messages: &'a [Message<'a>],
}

pub struct ChatTemplate {
    template: String,
    bos_token: String,
}

pub type Result<T> = std::result::Result<T, ChatTemplateError>;

#[derive(Debug, thiserror::Error)]
pub enum ChatTemplateError {
    #[error(transparent)]
    Utf8(#[from] std::str::Utf8Error),
    #[error(transparent)]
    Render(#[from] minijinja::Error),
}

impl ChatTemplate {
    pub unsafe fn new(gguf: *mut gguf_context) -> Result<Self> {

        let key = |name: &CStr| gguf_find_key(gguf, name.as_ptr());

        let template = CStr::from_ptr(gguf_get_val_str(
            gguf,
            key(c"tokenizer.chat_template"),
        ))
            .to_str()?
            .to_owned();

        let bos_token_id = gguf_get_val_u32(
            gguf,
            key(c"tokenizer.ggml.bos_token_id"),
        );

        let bos_token = CStr::from_ptr(gguf_get_arr_str(
            gguf,
            key(c"tokenizer.ggml.tokens"),
            bos_token_id as usize,
        ))
            .to_str()?
            .to_owned();

        Ok(Self {
            template,
            bos_token,
        })
    }
}


impl ChatTemplate {
    pub fn render(&self, messages: &[Message<'_>]) -> Result<String> {

        let env = Environment::new();

        Ok(env.render_str(&self.template, Serde(TemplateContext {
            bos_token: &self.bos_token,
            add_generation_prompt: true,
            messages,
        }))?)
    }
}


