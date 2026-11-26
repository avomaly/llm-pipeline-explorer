"""
Stage 1: Tokenizer & BPE Engine
Interactive breakdown of text into subwords, tokenizer comparisons (GPT-2 vs Tiktoken vs BERT),
stress testing with emojis/rare words, and step-by-step educational BPE merge simulation.
"""

import streamlit as st
import pandas as pd
from typing import List, Dict, Any

from config import SAMPLE_TEXTS, BPE_TOY_PRESETS, AVAILABLE_MODELS
from utils.model_loader import (
    get_gpt2_tokenizer,
    get_bert_tokenizer,
    get_tiktoken_encoder
)
from utils.text_utils import (
    validate_input_text,
    render_token_badges,
    format_token_display_string,
    get_byte_representation
)
from utils.bpe_toy import run_toy_bpe, segment_word_with_bpe


def render_stage1(active_model_id: str):
    """
    Renders Stage 1: Tokenizer exploration interface.
    """
    st.markdown("## 🧩 Stage 1: Tokenization — From Characters to Discrete Symbols")
    st.markdown(
        """
        > **Core Concept:** Neural networks cannot read letters or words directly. 
        > They operate on vectors and numbers. The **tokenizer** is the very first stage of every LLM: 
        > it chops continuous raw text into a sequence of discrete numeric **Token IDs** using a fixed subword vocabulary.
        """
    )

    # ---------------------------------------------------------
    # 1. User Input Section
    # ---------------------------------------------------------
    st.subheader("1. Enter Text to Tokenize")
    col_input, col_preset = st.columns([3, 2])

    with col_preset:
        selected_preset = st.selectbox(
            "Quick Presets:",
            options=list(SAMPLE_TEXTS.keys()),
            index=0,
            help="Choose an educational preset to see how different linguistic patterns are tokenized."
        )

    with col_input:
        user_input = st.text_area(
            "Input Text:",
            value=SAMPLE_TEXTS[selected_preset],
            height=90,
            help="Type custom text, emojis, code, or rare words."
        )

    val_res = validate_input_text(user_input, max_chars=800)
    if val_res.message and not val_res.text:
        st.info(val_res.message)
        return
    elif val_res.is_truncated:
        st.warning(val_res.message)

    clean_text = val_res.text

    # Load Tokenizers
    gpt2_tok = get_gpt2_tokenizer(active_model_id)
    bert_tok = get_bert_tokenizer()
    tik_enc = get_tiktoken_encoder()

    # ---------------------------------------------------------
    # 2. Visual Token Breakdown (Active Model)
    # ---------------------------------------------------------
    st.markdown("---")
    st.subheader(f"2. Active Tokenizer: `{active_model_id}` (Byte-Level BPE)")

    # Tokenize with active GPT-2 tokenizer
    encoding = gpt2_tok(clean_text, return_offsets_mapping=True, add_special_tokens=False)
    token_ids = encoding["input_ids"]
    raw_tokens = [gpt2_tok.decode([tid]) for tid in token_ids]
    # Hugging Face internal token representations (shows 'Ġ' for leading spaces)
    hf_tokens = gpt2_tok.convert_ids_to_tokens(token_ids)

    # Metrics Row
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.metric("Total Tokens", len(token_ids))
    with m_col2:
        st.metric("Character Count", len(clean_text))
    with m_col3:
        chars_per_tok = round(len(clean_text) / max(len(token_ids), 1), 2)
        st.metric("Chars per Token", chars_per_tok)
    with m_col4:
        st.metric("Vocabulary Size", f"{gpt2_tok.vocab_size:,}")

    st.markdown("**Interactive Token Stream (Hover over each badge for details):**")
    badge_html = render_token_badges(hf_tokens, token_ids)
    st.markdown(badge_html, unsafe_allow_html=True)

    with st.expander("🔍 View Detailed Token Table (IDs, Bytes & Characters)"):
        table_rows = []
        for idx, (tid, hf_tok, decoded) in enumerate(zip(token_ids, hf_tokens, raw_tokens)):
            table_rows.append({
                "Index": idx,
                "Token ID": tid,
                "Subword Token": format_token_display_string(hf_tok),
                "Decoded String": repr(decoded),
                "Length (Chars)": len(decoded),
                "UTF-8 Bytes": get_byte_representation(hf_tok)
            })
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True)

    # ---------------------------------------------------------
    # 3. Side-by-Side Tokenizer Comparison
    # ---------------------------------------------------------
    st.markdown("---")
    st.subheader("3. Side-by-Side Tokenizer Comparison")
    st.markdown(
        """
        Different models use different tokenization algorithms and vocabulary sizes. 
        Notice how vocabulary size directly impacts **compression ratio** (fewer tokens for the same sentence).
        """
    )

    # GPT-2 BPE
    gpt2_ids = token_ids
    gpt2_subwords = [format_token_display_string(t) for t in hf_tokens]

    # Tiktoken cl100k_base (GPT-4 / ChatGPT)
    tik_ids = tik_enc.encode(clean_text)
    tik_subwords = [repr(tik_enc.decode([tid])) for tid in tik_ids]

    # BERT WordPiece
    bert_ids = bert_tok.encode(clean_text, add_special_tokens=False)
    bert_tokens = bert_tok.convert_ids_to_tokens(bert_ids)
    bert_subwords = [format_token_display_string(t) for t in bert_tokens]

    comp_col1, comp_col2, comp_col3 = st.columns(3)

    with comp_col1:
        st.markdown("#### 1️⃣ GPT-2 / DistilGPT2")
        st.caption("Algorithm: **Byte-Pair Encoding (BPE)** | Vocab: **50,257**")
        st.metric("Token Count", len(gpt2_ids))
        st.metric("Chars / Token", round(len(clean_text) / max(len(gpt2_ids), 1), 2))
        st.code(" | ".join(gpt2_subwords), language="text")

    with comp_col2:
        st.markdown("#### 2️⃣ Tiktoken `cl100k_base` (GPT-4)")
        st.caption("Algorithm: **Byte-Pair Encoding (BPE)** | Vocab: **100,277**")
        st.metric("Token Count", len(tik_ids))
        st.metric("Chars / Token", round(len(clean_text) / max(len(tik_ids), 1), 2))
        st.code(" | ".join(tik_subwords), language="text")

    with comp_col3:
        st.markdown("#### 3️⃣ BERT `bert-base-uncased`")
        st.caption("Algorithm: **WordPiece** | Vocab: **30,522**")
        st.metric("Token Count", len(bert_ids))
        st.metric("Chars / Token", round(len(clean_text) / max(len(bert_ids), 1), 2))
        st.code(" | ".join(bert_subwords), language="text")

    # ---------------------------------------------------------
    # 4. Stress Test: Emojis, Rare Words & Code
    # ---------------------------------------------------------
    st.markdown("---")
    st.subheader("4. Edge Cases: Emojis, Rare Words & Numbers")
    st.markdown("Select a challenging input to see how subword algorithms handle non-standard text:")

    stress_tests = {
        "Compound Rare Word": "unflappable antidisestablishmentarianism",
        "Compound Emoji (Family)": "👨‍👩‍👧‍👦 🚀✨",
        "Repeated & Large Numbers": "1234567890 987654321",
        "Python Code": "for idx in range(10): print(f'Epoch {idx}')",
    }
    chosen_stress = st.selectbox("Select Stress Case:", list(stress_tests.keys()))
    stress_text = stress_tests[chosen_stress]

    st_col_a, st_col_b, st_col_c = st.columns(3)
    with st_col_a:
        s_g_ids = gpt2_tok.encode(stress_text)
        s_g_toks = [format_token_display_string(t) for t in gpt2_tok.convert_ids_to_tokens(s_g_ids)]
        st.markdown(f"**GPT-2 ({len(s_g_ids)} tokens):**")
        st.write(s_g_toks)
    with st_col_b:
        s_t_ids = tik_enc.encode(stress_text)
        s_t_toks = [repr(tik_enc.decode([tid])) for tid in s_t_ids]
        st.markdown(f"**Tiktoken cl100k ({len(s_t_ids)} tokens):**")
        st.write(s_t_toks)
    with st_col_c:
        s_b_ids = bert_tok.encode(stress_text, add_special_tokens=False)
        s_b_toks = [format_token_display_string(t) for t in bert_tok.convert_ids_to_tokens(s_b_ids)]
        st.markdown(f"**BERT ({len(s_b_ids)} tokens):**")
        st.write(s_b_toks)

    # ---------------------------------------------------------
    # 5. Interactive BPE Merge Simulator (Educational Lab)
    # ---------------------------------------------------------
    st.markdown("---")
    st.subheader("5. Interactive BPE Merge Simulator (How BPE Actually Learns)")
    st.markdown(
        """
        BPE builds vocabulary bottom-up from a training corpus. 
        It starts with basic individual characters, counts the most frequent adjacent character pair, 
        and **merges** that pair into a brand new subword token. 
        Adjust the slider to watch the vocabulary grow step-by-step:
        """
    )

    bpe_corpus_choice = st.selectbox(
        "Choose Training Toy Corpus:",
        options=list(BPE_TOY_PRESETS.keys()),
        index=0
    )
    bpe_corpus = BPE_TOY_PRESETS[bpe_corpus_choice]

    num_merges = st.slider("Number of BPE Merge Iterations (K):", min_value=1, max_value=12, value=6)

    # Run educational BPE
    bpe_result = run_toy_bpe(bpe_corpus, num_merges=num_merges)
    learned_merges = bpe_result["learned_merges"]

    bpe_col1, bpe_col2 = st.columns([3, 2])

    with bpe_col1:
        st.markdown("**Step-by-Step Merge History:**")
        merge_table = []
        for m in learned_merges:
            merge_table.append({
                "Step": f"#{m['step']}",
                "Best Pair Merged": f"('{m['pair'][0]}', '{m['pair'][1]}')",
                "Frequency in Corpus": m["frequency"],
                "New Token Created": f"'{m['new_token']}'",
                "Total Vocab Size": m["current_vocab_size"]
            })
        st.dataframe(pd.DataFrame(merge_table), use_container_width=True)

    with bpe_col2:
        st.markdown("**Vocabulary Stats:**")
        st.write(f"- Initial Base Alphabet ({len(bpe_result['initial_alphabet'])} symbols):")
        st.code(" ".join(bpe_result["initial_alphabet"]))
        st.write(f"- Final Learned Vocabulary ({len(bpe_result['final_vocabulary'])} tokens):")
        st.code(" ".join(bpe_result["final_vocabulary"]))

        st.markdown("**Test Unseen Word Segmentation:**")
        test_word = st.text_input("Enter a test word:", value="lowest")
        segmented_tokens = segment_word_with_bpe(test_word, learned_merges)
        st.write("Segmented Subwords:")
        st.code(" + ".join(segmented_tokens) if segmented_tokens else "None")

    # ---------------------------------------------------------
    # 6. Teaching Layer & Viva Cheat Sheet
    # ---------------------------------------------------------
    st.markdown("---")
    with st.expander("📚 Explain This: Why Subword Tokenization Matters (Viva Notes)"):
        st.markdown(
            """
            ### 1. The Tokenization Spectrum
            | Method | Pros | Cons |
            | :--- | :--- | :--- |
            | **Character-level** | Tiny vocabulary (~256 symbols), zero Out-Of-Vocabulary (OOV) | Huge sequence lengths (4x-5x longer), self-attention cost $O(N^2)$ explodes, characters lack semantic meaning |
            | **Word-level** | Intuitive, sequences are compact | Infinite vocabulary (millions of words), cannot handle misspellings or rare words, massive embedding matrices |
            | **Subword (BPE)** | **Optimal trade-off:** Frequent words remain whole (`the`, `dog`), rare words split gracefully into meaningful morphemes (`un-`, `flap-`, `pable`) | Requires training phase, tokenizer bugs can affect model reasoning |

            ---

            ### 2. Byte-Level BPE (GPT-2's Innovation)
            - Standard BPE operates on Unicode characters. But Unicode contains over 149,000 characters, leading to a bloated base alphabet.
            - **GPT-2's breakthrough:** Treat raw text as a sequence of **UTF-8 bytes**!
            - Base alphabet is strictly the **256 distinct byte values** ($0 \dots 255$).
            - **Zero OOV Guarantee:** Since any Unicode character or emoji is just 1 to 4 UTF-8 bytes, a byte-level BPE tokenizer **can represent every single text input without ever needing an `<UNK>` (Unknown) token**.

            ---

            ### 3. Viva & Interview Questions
            - **Q: What is the `Ġ` character in GPT-2 tokenizer outputs?**  
              *A:* `Ġ` (Unicode U+0120) is Hugging Face's visual placeholder for a **leading whitespace**. In GPT-2, spaces are attached to the beginning of the subsequent word (e.g. `' fox'` is one token `Ġfox`), preserving spacing without an explicit space token.
            - **Q: How does Tiktoken `cl100k_base` achieve higher compression than GPT-2?**  
              *A:* Tiktoken uses a larger vocabulary (~100,000 tokens vs 50,257) trained on code, multilingual text, and common web patterns. A larger vocabulary merges longer common phrases and multi-digit numbers into single tokens, reducing token count by ~15-20%.
            - **Q: What is the difference between BPE and WordPiece?**  
              *A:* BPE chooses the pair with the **highest frequency** in the corpus. WordPiece (used by BERT) chooses the pair that maximizes the **likelihood** of the training data according to a unigram language model.
            """
        )
