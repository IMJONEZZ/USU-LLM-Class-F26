---
base_model: EleutherAI/pythia-1.4b-deduped
library_name: peft
pipeline_tag: text-generation
tags:
- lora
- english
---

# English dictionary-gloss selection adapter

This PEFT LoRA adapter is the translator's default meaning-selection model. Given an English sentence, target occurrence, and English dictionary gloss candidates, it selects an exact gloss or an uncertainty marker under a decoding constraint. Spanish vocabulary selection and GF realization happen separately. The base model and tokenizer are required for inference.

The adapter configuration and saved validation/test completion losses are in this directory. The precise training-data revision and training invocation for this artifact have not been independently verified. Exact gloss membership does not guarantee contextual correctness, and the model can choose a wrong sense. See [gloss model documentation](../../docs/gloss-model.md), [training](../../docs/training.md), and [evaluation limitations](../../docs/evaluation.md). Check the base model and dictionary licenses before redistribution.
