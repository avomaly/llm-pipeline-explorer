"""
Cached Model and Tokenizer Loader
Uses @st.cache_resource so all Hugging Face and tiktoken models download and load
into memory exactly once during the Streamlit application lifecycle.
"""

import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
import tiktoken
from sentence_transformers import SentenceTransformer

from config import (
    DEFAULT_MODEL_ID,
    BERT_MODEL_ID,
    TIKTOKEN_ENCODING_ID,
    SENTENCE_MODEL_ID
)


@st.cache_resource(show_spinner=False)
def get_gpt2_tokenizer(model_id: str = DEFAULT_MODEL_ID):
    """
    Load and cache the GPT-2 / DistilGPT2 Byte-Pair Encoding (BPE) tokenizer.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    return tokenizer


@st.cache_resource(show_spinner=False)
def get_gpt2_model(model_id: str = DEFAULT_MODEL_ID):
    """
    Load and cache the GPT-2 / DistilGPT2 Causal LM model on CPU.
    Configured with output_attentions=True to expose internal attention weights.
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        output_attentions=True,
        output_hidden_states=True
    )
    model.eval()  # Set model to evaluation mode (disables dropout)
    return model


@st.cache_resource(show_spinner=False)
def get_bert_tokenizer():
    """
    Load and cache the BERT WordPiece tokenizer for comparison.
    """
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_ID)
    return tokenizer


@st.cache_resource(show_spinner=False)
def get_tiktoken_encoder(encoding_name: str = TIKTOKEN_ENCODING_ID):
    """
    Load and cache the tiktoken BPE encoder (cl100k_base used in GPT-3.5 / GPT-4).
    """
    encoder = tiktoken.get_encoding(encoding_name)
    return encoder


@st.cache_resource(show_spinner=False)
def get_sentence_transformer(model_id: str = SENTENCE_MODEL_ID):
    """
    Load and cache the SentenceTransformer model (all-MiniLM-L6-v2) for sentence embeddings.
    """
    model = SentenceTransformer(model_id)
    return model
