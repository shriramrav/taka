use super::{
    modules::{attention, block, embedding, ffn, lm_head, rms_norm},
    resources::ModelResources,
    kv_resources::{self, KvResources},
    ForwardContext, Module,
};

use std::ffi::{CStr, CString};

use crate::ggml::{backend::GgmlBackend, GgmlOwned, ffi::*};

pub struct Model {
    embedding: embedding::Embedding,
    blocks: Vec<block::Block>,
    output_norm: rms_norm::RmsNorm,
    lm_head: lm_head::LmHead,
    pub kv_resources: KvResources,
    pub resources: ModelResources,
}

pub struct Args {
    pub token_ids: *mut ggml_tensor,
    pub positions: *mut ggml_tensor,
}

pub struct Output {
    pub logits: *mut ggml_tensor,
}

impl Model {
    pub unsafe fn new(
        resources: ModelResources,
        backend: &GgmlBackend,
        kv_cache_capacity: i64, // max tokens
    ) -> Self {
        let ctx = resources.tensors.as_ptr();
        let gguf = resources.gguf.as_ptr();

        // metadata

        let key = |name: &CStr| gguf_find_key(gguf, name.as_ptr());
        let u32 = |name| gguf_get_val_u32(gguf, key(name));
        let f32 = |name| gguf_get_val_f32(gguf, key(name));
        let tensor = |name: &CStr| ggml_get_tensor(ctx, name.as_ptr());

        let n_blocks = u32(c"llama.block_count");
        let n_heads = u32(c"llama.attention.head_count") as i64;
        let n_kv_heads = u32(c"llama.attention.head_count_kv") as i64;
        let head_dim = u32(c"llama.embedding_length") as i64 / n_heads;
        let eps = f32(c"llama.attention.layer_norm_rms_epsilon");

        let rope_freq_base = f32(c"llama.rope.freq_base");
        let rope_freqs = tensor(c"rope_freqs.weight");
        let rope_context = u32(c"llama.context_length") as i32;

        // KV cache allocation

        let (kv_resources, kv_caches) = kv_resources::allocate(
            backend,
            n_blocks as usize,
            head_dim,
            n_kv_heads,
            kv_cache_capacity,
        );

        // architecture template

        let embedding = embedding::Embedding {
            weight: tensor(c"token_embd.weight"),
        };

        let mut blocks = Vec::with_capacity(n_blocks as usize);

        for (i, kv_cache) in kv_caches.into_iter().enumerate() {
            let weight = |name| {
                let name = CString::new(format!("blk.{i}.{name}.weight")).unwrap();
                tensor(&name)
            };

            blocks.push(block::Block {
                attn_norm: rms_norm::RmsNorm {
                    weight: weight("attn_norm"),
                    eps,
                },
                attention: attention::Attention {
                    wq: weight("attn_q"),
                    wk: weight("attn_k"),
                    wv: weight("attn_v"),
                    wo: weight("attn_output"),
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    rope_freqs,
                    rope_freq_base,
                    rope_context,
                    kv_cache,
                },
                ffn_norm: rms_norm::RmsNorm {
                    weight: weight("ffn_norm"),
                    eps,
                },
                ffn: ffn::Ffn {
                    w_gate: weight("ffn_gate"),
                    w_up: weight("ffn_up"),
                    w_down: weight("ffn_down"),
                },
            });
        }

        let output_norm = rms_norm::RmsNorm {
            weight: tensor(c"output_norm.weight"),
            eps,
        };

        let output_weight = tensor(c"output.weight");

        let lm_head = lm_head::LmHead {
            weight: if output_weight.is_null() {
                embedding.weight
            } else {
                output_weight
            },
        };

        Self {
            embedding,
            blocks,
            output_norm,
            lm_head,
            kv_resources,
            resources,
        }
    }
}

impl Module<Args, Output> for Model {
    unsafe fn forward(&self, ctx: &ForwardContext, args: Args) -> Output {
        let Args { token_ids, positions } = args;

        let mut hidden_states = self.embedding
            .forward(ctx, embedding::Args { token_ids })
            .hidden_states;

        for block in &self.blocks {
            hidden_states = block
                .forward(ctx, block::Args { hidden_states, positions })
                .hidden_states;
        }

        hidden_states = self.output_norm
            .forward(ctx, rms_norm::Args { hidden_states })
            .hidden_states;

        let logits = self.lm_head
            .forward(ctx, lm_head::Args { hidden_states })
            .logits;

        Output { logits }
    }
}
