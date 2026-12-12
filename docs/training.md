# LoRA training and data

`src/training.py` fine-tunes Pythia/GPT-NeoX with PEFT LoRA for `structure`, `gloss`, or `both`. The runtime defaults use **two separate adapters**. The script defaults to `--task both`; specify the task explicitly for separate models. Use new output directories to avoid overwriting the adapters used by the demo.

```bash
uv run python src/training.py --task structure \
  --model EleutherAI/pythia-1.4b-deduped \
  --output-dir models/structure-experiment --epochs 10

uv run python src/training.py --task gloss \
  --model EleutherAI/pythia-1.4b-deduped \
  --output-dir models/gloss-experiment --epochs 10
```

The script logs preparation stages before training, then uses a progress bar and loss logging every 10 steps. Validation and checkpoint saving are configured once per epoch. The default early-stopping patience is one validation evaluation; `--early-stopping-patience 0` disables it. Since evaluations are epoch-based, default early stopping happens at an evaluation boundary, not mid-epoch. It reloads the checkpoint with the lowest validation loss, saves the resulting adapter/tokenizer, and evaluates the relevant test split(s). Validation/test loss is completion-token loss, not translation accuracy.

The training script currently configures LoRA rank 16, alpha 32, dropout 0.05, and `query_key_value` target modules. It masks prompt tokens from the loss, uses gradient checkpointing, and caps sequence length to the model's context. Batch size defaults to 2, gradient accumulation to 4, learning rate to 2e-4, epochs to 3 and seed to 42. Review [all generated arguments and installed adapter configurations](reference/generated.md). GPU memory needs depend on model, sequence length, batch size and runtime. A 1.4B model is less memory demanding than the 6.9B/12B variants, but successful fitting on a particular GPU is not guaranteed.

`data/structural_examples` contains controlled synthetic sentence/analysis pairs; `data/gloss_examples` contains occurrence-level dictionary gloss labels and some uncertainty labels. Rows and split sizes are summarized in [generated counts](reference/generated.md#dataset-row-counts); usable samples can be fewer after filtering or tokenization. Labels are assistant-authored, not independently verified, and group/vocabulary overlap limits generalization claims. See each data directory's README. Keep genuinely new, human-reviewed examples separate from development and training.

The installed adapters' configurations and saved metric JSON files document actual artifacts; they do not by themselves prove their precise training data revision or invocation. Record commands, source commit, data hashes, environment, GPU, seeds and checkpoints for future runs. The model-loading code may fetch uncached Hugging Face base weights.
