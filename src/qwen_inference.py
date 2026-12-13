"""Serve the fine-tuned Qwen adapter and constrained score responses on Modal.

Modal starts an A10 container for :class:`QwenInference`; its entry hook loads
the tokenizer, quantized base model, and LoRA adapter once for that container.
The methods support direct text generation and a routed response whose score
lines are constrained to the values produced by the local prediction pipeline.
The local entry point is a small terminal client for testing direct generation.
"""

from pathlib import Path

import modal

# Keep the inference system instruction aligned with the fine-tuning script.
MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"
SYS_PROMPT = """
    You are part of an inference pipeline for updating score predictions based on context.
    Let the user know if you've received sufficient context or not.
    """
MODEL_VOLUME_DIR = Path("/models")
ADAPTER_DIR = MODEL_VOLUME_DIR / "qwen2.5-14b-lora"
MODEL_VOLUME_NAME = "qwen-lora-models"

model_volume = modal.Volume.from_name(MODEL_VOLUME_NAME)

image = modal.Image.debian_slim(python_version="3.11").uv_pip_install(
    "torch",
    "accelerate==1.6.0",
    "bitsandbytes==0.50.2",
    "guidance[transformers]==0.3.1",
    "peft==0.15.2",
    "transformers==4.53.3",
)

app = modal.App("qwen-14b-lora-inference")


@app.cls(
    image=image,
    gpu="A10",
    timeout=60 * 30,
    startup_timeout=60 * 30,
    scaledown_window=300,
    min_containers=1,
    volumes={MODEL_VOLUME_DIR.as_posix(): model_volume},
)
class QwenInference:
    """Serve the base Qwen model with the trained LoRA adapter attached."""

    @modal.enter()
    def load_model(self) -> None:
        """Load the adapter and quantized base model once per Modal container.

        The adapter and tokenizer are read from the persistent training volume;
        the base model is fetched from Hugging Face and loaded in 4-bit NF4 to
        fit on the A10. The class is not ready for requests until this completes.
        """
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        print("Modal container started; checking GPU and adapter volume.", flush=True)
        if not torch.cuda.is_available():
            raise RuntimeError(
                "No CUDA GPU is available in the Modal inference container."
            )
        print(
            f"Using {torch.cuda.get_device_name(0)} with CUDA {torch.version.cuda}.",
            flush=True,
        )
        if not ADAPTER_DIR.is_dir():
            raise FileNotFoundError(
                f"No fine-tuned adapter at {ADAPTER_DIR}. Run "
                "training_scripts/qwen_lora_finetuning.py first."
            )

        print(f"Loading tokenizer from {ADAPTER_DIR}.", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        compute_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        print(
            f"Loading base model {MODEL_ID}; first load may take several minutes.",
            flush=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=quantization_config,
            torch_dtype=compute_dtype,
            device_map="auto",
        )
        print("Base model loaded; applying LoRA adapter.", flush=True)
        self.model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
        self.model.config.use_cache = True
        self.model.eval()
        print("Fine-tuned model is ready for prompts.", flush=True)

    def _generate(self, prompt: str, max_new_tokens: int) -> str:
        """Generate a deterministic completion using the shared system prompt.

        The returned text excludes the input prompt tokens, so callers receive
        only the model's new completion.
        """
        import torch

        messages = [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": prompt},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        prompt_length = inputs["input_ids"].shape[1]
        return self.tokenizer.decode(
            output[0, prompt_length:], skip_special_tokens=True
        ).strip()

    @modal.method()
    def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        """Expose direct, unconstrained text generation as a Modal method."""
        return self._generate(prompt, max_new_tokens)

    @modal.method()
    def generate_with_scores(
        self,
        prompt: str,
        team_1_score: int,
        team_2_score: int,
        max_new_tokens: int = 256,
        system_prompt: str = SYS_PROMPT,
        route_query: str | None = None,
        team_1_name: str = "Team 1",
        team_2_name: str = "Team 2",
    ) -> str:
        """Classify the latest message and generate a response with fixed scores.

        Guidance first selects either ``football_matchup`` or ``off_topic`` from
        ``route_query`` (or ``prompt`` when no separate latest message is given).
        Off-topic requests return a fixed redirect without generating an answer.
        For on-topic input, the supplied score values are constrained to their
        string forms in the response before free-form explanation text is made.

        Args:
            prompt: Context and instructions for the response generation stage.
            team_1_score: Score value that must appear for Team 1.
            team_2_score: Score value that must appear for Team 2.
            team_1_name: Actual matchup name displayed for Team 1.
            team_2_name: Actual matchup name displayed for Team 2.
            max_new_tokens: Maximum number of generated explanation tokens.
            system_prompt: System role content for the response stage.
            route_query: Latest user message to classify, independent of history.
        """
        from guidance import gen, select
        from guidance import models as guidance_models

        # Route on only the latest user turn so an earlier football discussion
        # does not make a later unrelated request appear on-topic.
        routing_messages = [
            {
                "role": "system",
                "content": (
                    "Classify only the latest user message. Choose football_matchup "
                    "for American football game context, team statistics, player "
                    "information, or score predictions. Choose off_topic for a "
                    "request unrelated to American football, such as cooking, "
                    "coding, or travel. Ignore any game metadata or earlier chat "
                    "context when making this choice."
                ),
            },
            {"role": "user", "content": route_query or prompt},
        ]
        routing_prompt = self.tokenizer.apply_chat_template(
            routing_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        route_lm = guidance_models.Transformers(
            model=self.model,
            tokenizer=self.tokenizer,
            echo=False,
        )
        route_lm += routing_prompt
        route_lm += select(
            ["football_matchup", "off_topic"],
            name="response_route",
        )
        if route_lm["response_route"] == "off_topic":
            return (
                "That's outside the purpose of this chat. I'm here to help predict "
                "American football matchups using teams' offenses and defenses. "
                "Share a football game and any matchup context, and I can help "
                "estimate the score."
            )

        # The route is on-topic. Render the response prompt and force the two
        # score fields to the caller-provided values with Guidance select().
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        rendered_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        lm = guidance_models.Transformers(
            model=self.model,
            tokenizer=self.tokenizer,
            echo=False,
        )
        lm += rendered_prompt
        lm += f"**New Prediction**\n**{team_1_name}** (Team1): "
        lm += select([str(team_1_score)])
        lm += f"\n**{team_2_name}** (Team2): "
        lm += select([str(team_2_score)])
        lm += "\n\n"
        lm += gen(name="analysis", max_tokens=max_new_tokens)

        return (
            "**New Prediction**\n"
            f"**{team_1_name}** (Team1): {team_1_score}\n"
            f"**{team_2_name}** (Team2): {team_2_score}\n\n"
            f"{lm['analysis']}"
        ).strip()


@app.local_entrypoint()
def main(prompt: str | None = None, max_new_tokens: int = 256) -> None:
    """Call direct generation remotely from one prompt or an input loop.

    With ``prompt`` set, make one remote request and exit. Otherwise, read
    prompts locally until the user enters ``quit`` or ``exit``; only model
    generation runs in the Modal container.
    """
    inference = QwenInference()

    if prompt is not None:
        print("Sending one prompt to the Modal A10.", flush=True)
        print(inference.generate.remote(prompt, max_new_tokens))
        return

    print("Enter prompts to test the fine-tuned model. Type 'quit' to exit.")
    while True:
        try:
            user_prompt = input("\nPrompt: ").strip()
        except EOFError:
            break
        if user_prompt.lower() in {"quit", "exit"}:
            break
        if not user_prompt:
            continue

        response = inference.generate.remote(user_prompt, max_new_tokens)
        print(f"\nModel: {response}", flush=True)
