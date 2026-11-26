"""
LLM Pipeline Explorer - Central Configuration
Stores model identifiers, presets, color palettes, and educational constants.
"""

# Model Identifiers
DEFAULT_MODEL_ID = "distilgpt2"
GPT2_MODEL_ID = "gpt2"
BERT_MODEL_ID = "bert-base-uncased"
TIKTOKEN_ENCODING_ID = "cl100k_base"
SENTENCE_MODEL_ID = "all-MiniLM-L6-v2"

# Available Models for Toggle
AVAILABLE_MODELS = {
    "distilgpt2 (Fastest, ~82M params, 300MB)": "distilgpt2",
    "gpt2 (Standard, ~124M params, 500MB)": "gpt2"
}

# Tokenizer Sample Presets
SAMPLE_TEXTS = {
    "Standard Sentence": "The quick brown fox jumps over the lazy dog.",
    "AI & Emojis": "Artificial Intelligence & Large Language Models are transforming 2026! 🚀🤖",
    "Python Code": "def attention(Q, K, V):\n    return softmax(Q @ K.T / sqrt(d_k)) @ V",
    "Rare & Morphological Words": "Antidisestablishmentarianism, unfriendliness, and transformerization are intriguing.",
    "Whitespace & Punctuation": "Hello, world!  Indented   text... and symbols: @#$%^&*()",
}

# BPE Toy Corpus Presets for Educational Walkthrough
BPE_TOY_PRESETS = {
    "Morphology (low / new / wide)": [
        "low", "low", "low", "low", "low",
        "lower", "lower",
        "lowest", "lowest", "lowest", "lowest", "lowest", "lowest",
        "newest", "newest", "newest", "newest", "newest", "newest",
        "wider", "wider", "wider",
        "newer", "newer"
    ],
    "Verbs & Inflections (hug / hugg)": [
        "hug", "hug", "hug", "hug", "hug",
        "hugs", "hugs", "hugs",
        "hugged", "hugged", "hugged", "hugged",
        "hugging", "hugging", "hugging", "hugging", "hugging", "hugging"
    ],
    "Simple Words": [
        "cat", "cat", "cats", "cats", "dog", "dogs", "bird", "birds"
    ]
}

# Color palette for alternating token badges (pleasant, accessible pastel colors)
TOKEN_PALETTE = [
    {"bg": "#DBEAFE", "border": "#3B82F6", "text": "#1E40AF"},  # Blue
    {"bg": "#DCFCE7", "border": "#22C55E", "text": "#15803D"},  # Green
    {"bg": "#FEF3C7", "border": "#F59E0B", "text": "#B45309"},  # Amber
    {"bg": "#FCE7F3", "border": "#EC4899", "text": "#BE185D"},  # Pink
    {"bg": "#EDE9FE", "border": "#8B5CF6", "text": "#6D28D9"},  # Purple
    {"bg": "#FEE2E2", "border": "#EF4444", "text": "#B91C1C"},  # Red
    {"bg": "#CCFBF1", "border": "#14B8A6", "text": "#0F766E"},  # Teal
    {"bg": "#FFEDD5", "border": "#F97316", "text": "#C2410C"},  # Orange
]
