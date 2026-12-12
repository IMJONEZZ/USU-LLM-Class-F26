---
base_model: EleutherAI/pythia-1.4b-deduped
library_name: peft
pipeline_tag: text-generation
tags:
- lora
- english
---

# English structural analysis adapter

This PEFT LoRA adapter is the translator's default structure model. Given an English sentence and a constrained JSON schema, it predicts a bounded statement structure, including lexical roles, tense, polarity, and noun-phrase attributes. The base model and tokenizer are required for inference. It is not a general translation model; downstream dictionary sense selection and GF realization are separate steps.

The adapter configuration and saved validation/test completion losses are in this directory. The precise training-data revision and training invocation for this artifact have not been independently verified. Synthetic labels and limited grammar mean that valid-looking output can still be wrong. See [structure model documentation](../../docs/structure-model.md), [training](../../docs/training.md), and [evaluation limitations](../../docs/evaluation.md). Check the base model and dictionary licenses before redistribution.
