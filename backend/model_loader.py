"""
Backend Model Cache
Loads Hugging Face and tiktoken models on demand and caches them in memory.
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
import tiktoken
from sentence_transformers import SentenceTransformer
import torch

from backend.config import (
    DEFAULT_MODEL_ID,
    BERT_MODEL_ID,
    TIKTOKEN_ENCODING_ID,
    SENTENCE_MODEL_ID
)

_CACHE = {}


def get_gpt2_tokenizer(model_id: str = DEFAULT_MODEL_ID):
    key = f"tok_{model_id}"
    if key not in _CACHE:
        _CACHE[key] = AutoTokenizer.from_pretrained(model_id)
    return _CACHE[key]


def get_gpt2_model(model_id: str = DEFAULT_MODEL_ID):
    key = f"model_{model_id}"
    if key not in _CACHE:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            output_attentions=True,
            output_hidden_states=True
        )
        model.eval()
        _CACHE[key] = model
    return _CACHE[key]


def get_bert_tokenizer():
    if "bert_tok" not in _CACHE:
        _CACHE["bert_tok"] = AutoTokenizer.from_pretrained(BERT_MODEL_ID)
    return _CACHE["bert_tok"]


def get_tiktoken_encoder(encoding_name: str = TIKTOKEN_ENCODING_ID):
    if "tiktoken" not in _CACHE:
        _CACHE["tiktoken"] = tiktoken.get_encoding(encoding_name)
    return _CACHE["tiktoken"]


def get_sentence_transformer(model_id: str = SENTENCE_MODEL_ID):
    if "sentence_model" not in _CACHE:
        _CACHE["sentence_model"] = SentenceTransformer(model_id)
    return _CACHE["sentence_model"]
