"""Token-constrained Transformers generation using LM Format Enforcer."""

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


class ConstrainedGenerationError(Exception):
    """The constrained backend could not produce a complete valid result."""


def _parser_for_schema(schema: dict[str, Any]):
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.characterlevelparser import StringParser, UnionParser

    properties = schema.get("properties", {})
    if (
        schema.get("type") == "object"
        and set(properties) == {"gloss"}
        and schema.get("required") == ["gloss"]
        and schema.get("additionalProperties") is False
        and properties["gloss"].get("type") == "string"
        and properties["gloss"].get("enum")
    ):
        # Matching serialized JSON strings also handles quotes, backslashes and Unicode.
        options = [
            StringParser(
                json.dumps({"gloss": value}, ensure_ascii=True, separators=(",", ":"))
            )
            for value in properties["gloss"]["enum"]
        ]
        return UnionParser(options)
    return JsonSchemaParser(schema)


class TransformersConstrainedDecoder:
    def __init__(self, model: Any, tokenizer: Any, *, max_new_tokens: int = 512):
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer must define an EOS token")
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self._tokenizer_data = None

    def _get_tokenizer_data(self):
        if self._tokenizer_data is None:
            from lmformatenforcer.integrations.transformers import (
                build_token_enforcer_tokenizer_data,
            )

            self._tokenizer_data = build_token_enforcer_tokenizer_data(self.tokenizer)
        return self._tokenizer_data

    @classmethod
    def _load(cls, model_name: str, *, max_new_tokens: int, local_files_only: bool):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        options = {"local_files_only": True} if local_files_only else {}
        if device == "cuda":
            options["dtype"] = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, **({"local_files_only": True} if local_files_only else {})
        )
        model = AutoModelForCausalLM.from_pretrained(model_name, **options)
        model.to(device)
        model.eval()
        return cls(model, tokenizer, max_new_tokens=max_new_tokens)

    @classmethod
    def from_pretrained(cls, model_name: str, *, max_new_tokens: int = 512):
        """Load a Hugging Face model ID or local directory using the usual cache."""
        try:
            return cls._load(
                model_name, max_new_tokens=max_new_tokens, local_files_only=False
            )
        except Exception as exc:
            raise ConstrainedGenerationError(
                f"Could not load model or tokenizer: {model_name}"
            ) from exc

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, max_new_tokens: int = 512):
        checkpoint = Path(path).expanduser()
        if not checkpoint.is_dir():
            raise ConstrainedGenerationError(
                f"Local model checkpoint not found: {checkpoint}"
            )
        try:
            return cls._load(
                str(checkpoint), max_new_tokens=max_new_tokens, local_files_only=True
            )
        except Exception as exc:
            raise ConstrainedGenerationError(
                f"Could not load local checkpoint: {checkpoint}"
            ) from exc

    def generate(self, prompt: str, schema: dict[str, Any]) -> str:
        try:
            import torch
            from lmformatenforcer.integrations.transformers import (
                build_transformers_prefix_allowed_tokens_fn,
            )

            Draft202012Validator.check_schema(schema)
            parser = _parser_for_schema(schema)
            allowed_tokens = build_transformers_prefix_allowed_tokens_fn(
                self._get_tokenizer_data(), parser
            )
            inputs = self.tokenizer(prompt, return_tensors="pt")
            inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
            prompt_length = inputs["input_ids"].shape[1]
            context_limit = getattr(
                getattr(self.model, "config", None), "max_position_embeddings", None
            )
            if isinstance(context_limit, int) and prompt_length >= context_limit:
                raise ConstrainedGenerationError(
                    f"Prompt contains {prompt_length} tokens and exceeds the available "
                    f"model context of {context_limit}; the candidate set is too large."
                )
            generation_limit = self.max_new_tokens
            if isinstance(context_limit, int):
                generation_limit = min(generation_limit, context_limit - prompt_length)
            with torch.inference_mode():
                result = self.model.generate(
                    **inputs,
                    max_new_tokens=generation_limit,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                    prefix_allowed_tokens_fn=allowed_tokens,
                )
            response = self.tokenizer.decode(
                result[0][prompt_length:], skip_special_tokens=True
            )
            try:
                value = json.loads(response)
            except json.JSONDecodeError as exc:
                generated_tokens = len(result[0]) - prompt_length
                if generated_tokens < generation_limit:
                    limit_note = " Generation stopped before the token limit."
                elif generation_limit < self.max_new_tokens:
                    limit_note = " Model context was exhausted; shorten the prompt."
                else:
                    limit_note = f" Reached generation limit={generation_limit}; try increasing --max-new-tokens."
                raise ConstrainedGenerationError(
                    f"Model output was incomplete or invalid JSON after {generated_tokens} tokens."
                    + limit_note
                ) from exc
            Draft202012Validator(schema).validate(value)
            return response
        except ConstrainedGenerationError:
            raise
        except Exception as exc:
            raise ConstrainedGenerationError(
                "Constrained generation failed or produced incomplete JSON"
            ) from exc
