# Translator documentation

This documentation describes the current English-to-Spanish translator, its two LoRA adapters used for English analysis, dictionary, GF grammar, local web application, and evaluation. Paths and commands assume the repository root. For a quick start, see [deployment](deployment.md).

| Part | Guide |
| --- | --- |
| Translation theory and position in the field | [Translation approach](translation-approach.md) |
| System architecture and inference | [Inference pipeline](inference-pipeline.md) |
| English structure model | [Structure model](structure-model.md) |
| English meaning-selection model | [Gloss model](gloss-model.md) |
| Constrained decoding and sampling | [Generation and sampling](generation.md) |
| Dictionary and Spanish grammar | [Dictionary and GF](dictionary-and-gf.md) |
| Training data and LoRA fine-tuning | [Training](training.md) |
| HTTP API and streaming protocol | [API](api.md) |
| Local and remote deployment | [Deployment](deployment.md) |
| Website and word tracing | [Frontend](frontend.md) |
| Testing, evaluation, and known limits | [Evaluation](evaluation.md) |
| Generated configurations, arguments, and counts | [Generated reference](reference/generated.md) |

Regenerate the reference with `uv run python scripts/generate_docs_reference.py` (Python 3.14 or newer is required to parse the source). This uses Python's AST and local JSON/JSONL artifacts; it does not load model weights, call a network service, or infer training provenance. Review the human-written guides when behavior changes.
