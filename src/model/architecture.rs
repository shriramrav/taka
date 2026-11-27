use super::{
    resources::ModelResources,
    modules::embedding::{self, Embedding},
    ForwardContext, Module,
};

use crate::ggml::{ffi::*, GgmlOwned};

pub struct Model {
    embedding: Embedding,
    pub resources: ModelResources,
}

pub struct Args {
    pub token_ids: *mut ggml_tensor,
}

pub struct Output {
    pub hidden_states: *mut ggml_tensor,
}

impl Model {
    pub unsafe fn new(resources: ModelResources) -> Self {
        let ctx = resources.tensors.as_ptr();

        let embedding = Embedding {
            weight: ggml_get_tensor(ctx, c"token_embd.weight".as_ptr()),
        };

        println!("Embedding shape: {:?}", (*embedding.weight).ne);

        Self {
            embedding,
            resources,
        }
    }
}

impl Module<Args, Output> for Model {
    unsafe fn forward(&self, ctx: &ForwardContext, args: Args) -> Output {
        let output = self.embedding.forward(
            ctx,
            embedding::Args {
                token_ids: args.token_ids,
            },
        );

        Output {
            hidden_states: output.hidden_states,
        }
    }
}
