import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .schema import SemanticSentence


class PythiaAnalyzer:
    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
        )
        self.model.eval()

    def analyze(self, sentence: str) -> SemanticSentence:
        prompt = (
            "Analyze the English sentence into semantic JSON.\n"
            "Use English lemmas, not Spanish translations.\n"
            "Return JSON only.\n"
            "Use this structure:\n"
            '{"text":"...","sentence_type":"statement",'
            '"subject":{"text":"...","head":{"lemma":"...",'
            '"pos":"noun","sense_id":0},"determiner":"definite",'
            '"number":"singular"},'
            '"verb":{"text":"...","head":{"lemma":"...",'
            '"pos":"verb","sense_id":0},"tense":"present",'
            '"polarity":"positive"},'
            '"object":{"text":"...","head":{"lemma":"...",'
            '"pos":"noun","sense_id":0},"determiner":"definite",'
            '"number":"singular"}}\n'
            f"Sentence: {sentence}\nJSON:\n"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = output[0][inputs["input_ids"].shape[1] :]
        response = self.tokenizer.decode(generated, skip_special_tokens=True).strip()

        decoder = json.JSONDecoder()
        data, _ = decoder.raw_decode(response)
        return SemanticSentence.model_validate(data)
