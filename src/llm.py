from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from requests.models import Response
from urllib3.util.retry import Retry

from src.config import MODAL_URL, NO_TOKEN_ID, VLLM_URL, YES_TOKEN_ID

load_dotenv()
load_dotenv(".env.vllm")
import os

import requests


def send_request(prompt):
    url = MODAL_URL + VLLM_URL
    retry = Retry(
        total=5, backoff_factor=60, status_forcelist=[503], allowed_methods=["POST"]
    )

    headers = {"Authorization": f"Bearer {os.environ['VLLM_API_KEY']}"}
    body = {
        "model": "llm",
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0,
        "logprobs": 5,
        "allowed_token_ids": [YES_TOKEN_ID, NO_TOKEN_ID],
    }
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    response = session.post(url, json=body, headers=headers, timeout=60)
    response.raise_for_status()
    return response


def extract_logprobs(response: Response) -> dict:
    top_logprobs = response.json()["choices"][0]["logprobs"]["top_logprobs"][0]
    token_logprobs = {}
    for token in top_logprobs:
        if token.strip().lower() == "yes":
            token_logprobs["Yes"] = top_logprobs[token]
        elif token.strip().lower() == "no":
            token_logprobs["No"] = top_logprobs[token]
    if not token_logprobs:
        raise ValueError("LLM did not return tokens 'Yes' or 'No'")
    else:
        return token_logprobs


def return_text(response: Response) -> str:
    return response.json()["choices"][0]["text"]
