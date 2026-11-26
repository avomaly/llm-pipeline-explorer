"""
Educational Byte-Pair Encoding (BPE) Engine
Demonstrates how the BPE subword algorithm learns merges from raw characters,
how vocabulary grows step-by-step, and how new words are segmented.
Reference: Sennrich et al. (2016) "Neural Machine Translation of Rare Words with Subword Units"
"""

from collections import defaultdict
from typing import List, Dict, Tuple, Any


def build_initial_vocab(word_list: List[str]) -> Dict[str, int]:
    """
    Given a list of words, split each word into characters with an end-of-word marker '</w>'
    and count the frequency of each word pattern.
    Example: 'low' -> 'l o w </w>' with count = occurrences
    """
    vocab = defaultdict(int)
    for word in word_list:
        clean_word = word.strip().lower()
        if not clean_word:
            continue
        # Split into space-separated characters + end-of-word marker
        char_tokens = " ".join(list(clean_word)) + " </w>"
        vocab[char_tokens] += 1
    return dict(vocab)


def get_pair_stats(vocab: Dict[str, int]) -> Dict[Tuple[str, str], int]:
    """
    Count the frequency of all adjacent token pairs across the current vocabulary.
    """
    pairs = defaultdict(int)
    for word_tokens, freq in vocab.items():
        symbols = word_tokens.split()
        for i in range(len(symbols) - 1):
            pair = (symbols[i], symbols[i + 1])
            pairs[pair] += freq
    return dict(pairs)


def merge_vocab_pair(pair: Tuple[str, str], vocab: Dict[str, int]) -> Dict[str, int]:
    """
    Merge all occurrences of the specified pair in the vocabulary.
    Example: pair = ('e', 'r'), 'n e w e r </w>' -> 'n e w er </w>'
    """
    bigram = " ".join(pair)
    replacement = "".join(pair)
    new_vocab = {}

    for word_tokens, freq in vocab.items():
        # Replace the adjacent pair while ensuring word boundaries
        symbols = word_tokens.split()
        new_symbols = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
                new_symbols.append(replacement)
                i += 2
            else:
                new_symbols.append(symbols[i])
                i += 1
        new_vocab[" ".join(new_symbols)] = freq

    return new_vocab


def run_toy_bpe(corpus_words: List[str], num_merges: int = 10) -> Dict[str, Any]:
    """
    Executes the BPE training process iteratively, recording each step
    so students can visualize how subword units emerge from frequency.
    """
    vocab = build_initial_vocab(corpus_words)

    # Initial base alphabet (unique characters across corpus)
    initial_alphabet = set()
    for word_tokens in vocab.keys():
        for sym in word_tokens.split():
            initial_alphabet.add(sym)

    current_alphabet = set(initial_alphabet)
    merge_history = []

    for step in range(1, num_merges + 1):
        pairs = get_pair_stats(vocab)
        if not pairs:
            break

        # Find the pair with highest frequency
        best_pair = max(pairs, key=pairs.get)
        best_freq = pairs[best_pair]

        if best_freq < 1:
            break

        new_token = "".join(best_pair)
        current_alphabet.add(new_token)
        vocab = merge_vocab_pair(best_pair, vocab)

        merge_history.append({
            "step": step,
            "pair": best_pair,
            "frequency": best_freq,
            "new_token": new_token,
            "current_vocab_size": len(current_alphabet),
            "sample_corpus_snapshot": list(vocab.keys())[:6]
        })

    return {
        "initial_alphabet": sorted(list(initial_alphabet)),
        "learned_merges": merge_history,
        "final_vocabulary": sorted(list(current_alphabet)),
        "final_corpus": vocab
    }


def segment_word_with_bpe(word: str, learned_merges: List[Dict[str, Any]]) -> List[str]:
    """
    Segments a single unseen word using the ordered list of learned BPE merges.
    """
    clean_word = word.strip().lower()
    if not clean_word:
        return []

    symbols = list(clean_word) + ["</w>"]

    for merge in learned_merges:
        pair = merge["pair"]
        new_symbols = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
                new_symbols.append("".join(pair))
                i += 2
            else:
                new_symbols.append(symbols[i])
                i += 1
        symbols = new_symbols

    return symbols
