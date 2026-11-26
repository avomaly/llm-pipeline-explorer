"""
LLM Pipeline Explorer - Backend Configuration
Constants, model IDs, presets, and color palettes.
"""

DEFAULT_MODEL_ID = "distilgpt2"
GPT2_MODEL_ID = "gpt2"
BERT_MODEL_ID = "bert-base-uncased"
TIKTOKEN_ENCODING_ID = "cl100k_base"
SENTENCE_MODEL_ID = "all-MiniLM-L6-v2"

AVAILABLE_MODELS = {
    "distilgpt2": "distilgpt2 (Lightweight, ~82M params)",
    "gpt2": "gpt2 (Standard, ~124M params)"
}

SAMPLE_TEXTS = {
    "Standard Sentence": "The quick brown fox jumps over the lazy dog.",
    "AI & Emojis": "Artificial Intelligence & Large Language Models are transforming 2026! 🚀🤖",
    "Python Code": "def attention(Q, K, V):\n    return softmax(Q @ K.T / sqrt(d_k)) @ V",
    "Rare & Morphological Words": "Antidisestablishmentarianism, unfriendliness, and transformerization are intriguing.",
    "Whitespace & Punctuation": "Hello, world!  Indented   text... and symbols: @#$%^&*()"
}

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

PRESET_CLUSTERS = {
    "Animals": ["dog", "puppy", "cat", "kitten", "lion", "tiger", "wolf", "bear", "elephant"],
    "Countries & Cities": ["france", "paris", "germany", "berlin", "japan", "tokyo", "italy", "rome"],
    "Verbs & Actions": ["run", "sprint", "walk", "jump", "swim", "fly", "climb"],
    "Computer Tech": ["computer", "python", "algorithm", "database", "server", "code", "software"],
    "Royalty": ["king", "queen", "prince", "princess", "monarch", "emperor"]
}

DEFAULT_DOCUMENTS = [
    "Transformers utilize self-attention mechanisms to process tokens in parallel across sequence positions.",
    "Byte-Pair Encoding (BPE) merges the most frequent adjacent character pairs to build subword vocabularies.",
    "Positional encodings inject sequential order into the permutation-invariant self-attention layers.",
    "Embedding matrices map discrete token integer IDs into continuous high-dimensional vector representations.",
    "Autoregressive next-token prediction samples words from vocabulary logits using temperature scaling.",
    "Convolutional neural networks apply sliding spatial filters over grid structures for computer vision tasks.",
    "Recurrent neural networks maintain hidden states that are sequentially updated across time steps.",
    "Vector databases index dense embeddings using hierarchical graphs or inverted file indexes for fast search.",
    "Large language models undergo pre-training on web corpora followed by instruction fine-tuning and RLHF.",
    "Backpropagation computes partial derivatives of the loss with respect to weights using the chain rule."
]

TOKEN_PALETTE = [
    {"bg": "#DBEAFE", "border": "#3B82F6", "text": "#1E40AF"},
    {"bg": "#DCFCE7", "border": "#22C55E", "text": "#15803D"},
    {"bg": "#FEF3C7", "border": "#F59E0B", "text": "#B45309"},
    {"bg": "#FCE7F3", "border": "#EC4899", "text": "#BE185D"},
    {"bg": "#EDE9FE", "border": "#8B5CF6", "text": "#6D28D9"},
    {"bg": "#FEE2E2", "border": "#EF4444", "text": "#B91C1C"},
    {"bg": "#CCFBF1", "border": "#14B8A6", "text": "#0F766E"},
    {"bg": "#FFEDD5", "border": "#F97316", "text": "#C2410C"},
]
