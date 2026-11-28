// use std::ffi::CStr;

use std::{
    collections::HashMap, ffi::CStr
};

use crate::ggml::ffi::*;

pub type Result<T> = std::result::Result<T, TokenizerError>;

use crate::gguf;

use fancy_regex::Regex;

const REGEX_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    #[error(transparent)]
    Gguf(#[from] gguf::GgufError),
    #[error(transparent)]
    Utf8(#[from] std::str::Utf8Error),
    #[error(transparent)]
    FromUtf8(#[from] std::string::FromUtf8Error),
    #[error(transparent)]
    Regex(#[from] fancy_regex::Error),
    #[error("unknown token: {0}")]
    UnknownToken(String),
}

pub struct Tokenizer {
    merges: HashMap<(String, String), usize>,
    id_to_vocab: Vec<String>,
    vocab_to_id: HashMap<String, usize>,
    added_tokens: Vec<String>, // added after training
    byte_to_char: Vec<char>,
    char_to_byte: HashMap<char, u8>,
    regex: Regex,
}

enum Chunk<'a> {
    Text(&'a str),
    Special(&'a str),
}


impl Tokenizer {
    pub unsafe fn new(ctx: *mut gguf_context) -> Result<Self>{

        // merges

        let key = gguf_find_key(ctx, c"tokenizer.ggml.merges".as_ptr());

        let mut merges = HashMap::new();

        for i in 0..gguf_get_arr_n(ctx, key) {

            let (left, right) = CStr::from_ptr(gguf_get_arr_str(ctx, key, i))
                .to_str()?
                .split_once(' ')
                .unwrap();

            merges.insert((left.to_owned(), right.to_owned()), i);

        }

        // vocab

        let key = gguf_find_key(ctx, c"tokenizer.ggml.tokens".as_ptr());

        let mut id_to_vocab = Vec::new();

        for i in 0..gguf_get_arr_n(ctx, key) {

            let token = CStr::from_ptr(gguf_get_arr_str(ctx, key, i))
                .to_str()?
                .to_owned();

            id_to_vocab.push(token);

        }

        // added tokens

        let key = gguf_find_key(ctx, c"tokenizer.ggml.added_tokens".as_ptr());

        let mut added_tokens = Vec::new();

        let added_token_count = if key < 0 { 0 } else { gguf_get_arr_n(ctx, key) };
        for i in 0..added_token_count {

            let token = CStr::from_ptr(gguf_get_arr_str(ctx, key, i))
                .to_str()?
                .to_owned();

            added_tokens.push(token);

        }

        added_tokens.sort_by_key(|token| std::cmp::Reverse(token.len()));

        let mut vocab_to_id = HashMap::new();

        for (id, token) in id_to_vocab.iter().enumerate() {
            vocab_to_id.insert(token.clone(), id);
        }

        // byte mappings

        let mut byte_to_char = vec!['\0'; 256];
        let mut char_to_byte = HashMap::new();

        let preserved: Vec<u8> = (('!' as u8)..=('~' as u8))
            .chain(('¡' as u8)..=('¬' as u8))
            .chain(('®' as u8)..=('ÿ' as u8))
            .collect();

        for &byte in &preserved {
            let char = char::from(byte); 

            byte_to_char[byte as usize] = char; 
            char_to_byte.insert(char, byte);
        } 

        let mut n: u32 = 256;
        for byte in (0..=255).filter(|byte| !preserved.contains(byte)) {
            let char = char::from_u32(n).unwrap(); 

            byte_to_char[byte as usize] = char;
            char_to_byte.insert(char, byte);
            n += 1;
        }

        // regex

        let regex = Regex::new(REGEX_PATTERN)?;

        Ok(Tokenizer { 
            merges, 
            id_to_vocab, 
            vocab_to_id, 
            added_tokens, 
            byte_to_char, 
            char_to_byte, 
            regex,
        })
    }
}


impl Tokenizer {
    pub fn encode(&self, text: &str) -> Result<Vec<usize>>{

        // handle added tokens

        let mut parts = vec![Chunk::Text(text)];

        // for added_token in &self.added_tokens {
        for special_token in &self.id_to_vocab[128_000..] { // From Llama 3.1 specification

            let mut temp = Vec::new();

            for part in &parts {
                match part {
                    Chunk::Text(text) => {

                        let segments: Vec<&str> = text.split(special_token.as_str()).collect();

                        for i in 0..segments.len() {

                            if !segments[i].is_empty() {
                                temp.push(Chunk::Text(segments[i]));
                            }


                            if i < segments.len() - 1 {
                                temp.push(Chunk::Special(special_token));
                            }                            

                        }
                    },
                    Chunk::Special(text) => temp.push(Chunk::Special(text)),
                }
            }
            
            parts = temp;

        }

        // handle vocab tokens

        let mut tokens = Vec::new();

        for part in parts {
            match part {
                Chunk::Text(text) => {
                    for piece in self.regex.find_iter(text) {

                        let piece = piece?.as_str();

                        if !piece.is_empty() {
                            tokens.extend(self.resolve_piece(piece)?);
                        }
                    }
                },
                Chunk::Special(text) => {
                    let id = self.vocab_to_id.get(text).ok_or(
                        TokenizerError::UnknownToken(text.to_owned())
                    )?;
                
                    tokens.push(*id);
                }
            }
        }

        Ok(tokens)
    }
}

impl Tokenizer {
    fn resolve_piece(&self, piece: &str) -> Result<Vec<usize>> {

        let mut tokens = Vec::new();

        for byte in piece.bytes() {
            tokens.push(self.byte_to_char[byte as usize].to_string());
        }

        loop {
            let mut best: Option<(usize, usize)> = None;

            for i in 0..(tokens.len() - 1) {

                let pair = (tokens[i].to_owned(), tokens[i + 1].to_owned());
                let rank = self.merges.get(&pair);

                if rank.is_none() {
                    continue;
                }

                if best.is_none() || best.unwrap().0 > *rank.unwrap() {
                    best = Some((*rank.unwrap(), i));
                }
            }
            
            if best.is_none() {
                break;
            }

            let token_idx = best.unwrap().1;

            tokens[token_idx] = tokens[token_idx].to_owned() + &tokens[token_idx + 1];
            tokens.remove(token_idx + 1);

        }

        Ok(tokens.iter().map(|token| self.vocab_to_id[token]).collect())

    }
}

impl Tokenizer {
    pub fn decode(&self, tokens: &[usize]) -> Result<String> {

        let bytes = tokens
            .iter()
            .flat_map(|token_id| {
                let token = &self.id_to_vocab[*token_id];

                if self.added_tokens.contains(token) {
                    return token.bytes().collect::<Vec<u8>>();
                }

                token.chars()
                    .map(|character| self.char_to_byte[&character])
                    .collect::<Vec<u8>>()
            })
            .collect::<Vec<_>>();


        Ok(String::from_utf8(bytes)?)
    }
}

