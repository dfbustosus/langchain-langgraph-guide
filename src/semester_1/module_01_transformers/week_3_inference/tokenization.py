"""Byte Pair Encoding (BPE) tokenizer from scratch.

Implements the BPE algorithm described in Sennrich et al. (2016) and the
byte-level variant used by GPT-2 (Radford et al., 2019).

Mathematical Foundation
-----------------------
BPE is a data compression algorithm adapted for sub-word tokenization:

1. Start with a vocabulary of individual characters (or bytes).
2. Count all adjacent symbol pairs in the training corpus.
3. Merge the most frequent pair into a new symbol.
4. Repeat until the desired vocabulary size is reached.

The merge sequence defines a deterministic encoding: given a word, apply
the merges in the order they were learned to produce the sub-word sequence.

Key properties:
- Guarantees coverage of any input (falls back to byte/character level)
- Frequent words become single tokens; rare words decompose into sub-words
- Vocabulary size is a hyperparameter trading off granularity vs efficiency
- The merge table is learned from corpus statistics, not hand-designed

Byte-level BPE (GPT-2):
- Uses the 256 byte values as the base vocabulary
- No unknown tokens — every byte sequence can be encoded
- Avoids language-specific pre-processing (case folding, stemming)

References
----------
- Sennrich et al., "Neural Machine Translation of Rare Words with
  Subword Units" (ACL 2016)
- Radford et al., "Language Models are Unsupervised Multitask Learners"
  (GPT-2, 2019)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


class TokenizerFamily(Enum):
    """Tokenizer families commonly encountered in modern LLM systems."""

    BPE = "BPE"
    BYTE_BPE = "Byte-level BPE"
    SENTENCEPIECE = "SentencePiece-like"
    WORDPIECE = "WordPiece-like"


@dataclass(frozen=True)
class TokenizerComparison:
    """Token-count comparison for one text across tokenizer families."""

    text: str
    token_counts: dict[TokenizerFamily, int]
    chars_per_token: dict[TokenizerFamily, float]


# ---------------------------------------------------------------------------
# Pair counting
# ---------------------------------------------------------------------------


def byte_pair_counts(
    sequences: list[list[str]],
) -> dict[tuple[str, str], int]:
    """Count adjacent symbol pairs across all sequences.

    Args:
        sequences: List of tokenized words, where each word is a list
            of current sub-word symbols.

    Returns:
        Mapping from (symbol_a, symbol_b) to frequency count.
    """
    counts: dict[tuple[str, str], int] = {}
    for word in sequences:
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge_pair(
    sequences: list[list[str]],
    pair: tuple[str, str],
) -> list[list[str]]:
    """Merge all occurrences of *pair* in *sequences*.

    Scans each word left to right and joins adjacent symbols that match
    *pair* into a single new symbol.

    Args:
        sequences: Current sub-word decomposition of each word.
        pair: The (left, right) pair to merge.

    Returns:
        Updated sequences with the pair merged.
    """
    merged: list[list[str]] = []
    a, b = pair
    for word in sequences:
        new_word: list[str] = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                new_word.append(a + b)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        merged.append(new_word)
    return merged


# ---------------------------------------------------------------------------
# BPE Tokenizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MergeRule:
    """A single learned BPE merge rule."""

    pair: tuple[str, str]
    rank: int
    new_symbol: str


@dataclass
class BPETokenizer:
    """Byte Pair Encoding tokenizer trained from a text corpus.

    Attributes:
        merges: Ordered list of merge rules learned during training.
        vocab: Final vocabulary mapping symbol → integer id.
    """

    merges: list[MergeRule] = field(default_factory=list)
    vocab: dict[str, int] = field(default_factory=dict)

    # ── Training ──────────────────────────────────────────────────────

    @staticmethod
    def _corpus_to_sequences(corpus: str) -> list[list[str]]:
        """Split corpus into words represented as character lists.

        Each word is delimited by whitespace.  An end-of-word marker ``</w>``
        is appended so the tokenizer can distinguish word-final sub-words.
        """
        words = corpus.split()
        return [[*list(w), "</w>"] for w in words]

    def train(
        self,
        corpus: str,
        num_merges: int,
    ) -> list[MergeRule]:
        """Learn BPE merge rules from *corpus*.

        Iteratively finds the most frequent adjacent pair and merges it,
        recording each merge as a :class:`MergeRule`.

        Args:
            corpus: Training text.
            num_merges: Number of merge operations to perform.

        Returns:
            Ordered list of learned merge rules.
        """
        sequences = self._corpus_to_sequences(corpus)

        # Build initial character-level vocab
        char_set: set[str] = set()
        for word in sequences:
            char_set.update(word)

        self.merges = []
        for rank in range(num_merges):
            counts = byte_pair_counts(sequences)
            if not counts:
                break
            best_pair = max(counts, key=counts.__getitem__)
            new_symbol = best_pair[0] + best_pair[1]
            sequences = merge_pair(sequences, best_pair)
            rule = MergeRule(pair=best_pair, rank=rank, new_symbol=new_symbol)
            self.merges.append(rule)
            char_set.add(new_symbol)

        # Build vocabulary: assign integer ids
        self.vocab = {symbol: idx for idx, symbol in enumerate(sorted(char_set))}
        return self.merges

    # ── Encoding ──────────────────────────────────────────────────────

    def encode(self, text: str) -> list[int]:
        """Encode *text* into a list of token ids.

        Applies the learned merge rules in order to each word, then maps
        sub-word symbols to integer ids.

        Args:
            text: Input string.

        Returns:
            List of token ids.

        Raises:
            RuntimeError: If the tokenizer has not been trained.
        """
        if not self.vocab:
            raise RuntimeError("Tokenizer has not been trained; call train() first")

        words = text.split()
        ids: list[int] = []
        for w in words:
            symbols = [*list(w), "</w>"]
            # Apply each merge rule in order
            for rule in self.merges:
                i = 0
                merged: list[str] = []
                a, b = rule.pair
                while i < len(symbols):
                    if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                        merged.append(rule.new_symbol)
                        i += 2
                    else:
                        merged.append(symbols[i])
                        i += 1
                symbols = merged
            for sym in symbols:
                ids.append(self.vocab.get(sym, 0))
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode token ids back to text.

        Args:
            ids: List of token ids.

        Returns:
            Reconstructed string.
        """
        reverse_vocab = {v: k for k, v in self.vocab.items()}
        symbols = [reverse_vocab.get(i, "?") for i in ids]
        text = "".join(symbols)
        return text.replace("</w>", " ").rstrip()

    # ── Analysis ──────────────────────────────────────────────────────

    @property
    def vocab_size(self) -> int:
        """Number of symbols in the vocabulary."""
        return len(self.vocab)

    def compression_ratio(self, text: str) -> float:
        """Ratio of characters to tokens (higher = more compressed).

        Args:
            text: Input text.

        Returns:
            Characters per token.
        """
        tokens = self.encode(text)
        return len(text) / max(len(tokens), 1)


# ---------------------------------------------------------------------------
# Vocabulary statistics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VocabStats:
    """Summary statistics of a BPE vocabulary."""

    vocab_size: int
    num_merges: int
    mean_symbol_length: float
    max_symbol_length: int
    single_char_count: int
    multi_char_count: int
    compression_ratio: float


def analyze_vocabulary(
    tokenizer: BPETokenizer,
    sample_text: str,
) -> VocabStats:
    """Compute summary statistics of a trained tokenizer.

    Args:
        tokenizer: A trained :class:`BPETokenizer`.
        sample_text: Text used to compute the compression ratio.

    Returns:
        Vocabulary statistics.
    """
    symbols = list(tokenizer.vocab.keys())
    lengths = [len(s) for s in symbols]

    return VocabStats(
        vocab_size=tokenizer.vocab_size,
        num_merges=len(tokenizer.merges),
        mean_symbol_length=float(np.mean(lengths)),
        max_symbol_length=max(lengths),
        single_char_count=sum(1 for ln in lengths if ln == 1),
        multi_char_count=sum(1 for ln in lengths if ln > 1),
        compression_ratio=tokenizer.compression_ratio(sample_text),
    )


# ---------------------------------------------------------------------------
# Token frequency distribution
# ---------------------------------------------------------------------------


def token_frequency_distribution(
    tokenizer: BPETokenizer,
    corpus: str,
) -> NDArray[np.floating]:
    """Compute the empirical probability distribution over token ids.

    Args:
        tokenizer: Trained tokenizer.
        corpus: Text to analyze.

    Returns:
        Probability vector of shape ``(vocab_size,)``.
    """
    ids = tokenizer.encode(corpus)
    counts = np.zeros(tokenizer.vocab_size, dtype=np.float64)
    for token_id in ids:
        if 0 <= token_id < tokenizer.vocab_size:
            counts[token_id] += 1
    total = counts.sum()
    if total > 0:
        counts /= total
    return cast("NDArray[np.floating]", counts)


# ---------------------------------------------------------------------------
# Cross-tokenizer comparison
# ---------------------------------------------------------------------------


def _lexical_units(text: str) -> list[str]:
    """Split text into words, numbers, and punctuation units."""
    return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\w\s]", text)


def byte_bpe_like_tokens(text: str) -> list[str]:
    """Approximate byte-level BPE segmentation.

    This is a lightweight educational approximation that keeps punctuation
    separate and greedily chunks alphanumeric spans into 4-character pieces,
    reflecting the relatively aggressive compression of byte-level BPE.
    """
    tokens: list[str] = []
    for unit in _lexical_units(text):
        if re.fullmatch(r"[A-Za-z0-9']+", unit):
            start = 0
            while start < len(unit):
                prefix = "Ġ" if start == 0 else ""
                tokens.append(prefix + unit[start : start + 4])
                start += 4
        else:
            tokens.append(unit)
    return tokens


def sentencepiece_like_tokens(text: str) -> list[str]:
    """Approximate SentencePiece-style segmentation with whitespace markers."""
    tokens: list[str] = []
    for word in text.split():
        pieces = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\w\s]", word)
        for piece in pieces:
            if re.fullmatch(r"[A-Za-z0-9']+", piece):
                start = 0
                first = True
                while start < len(piece):
                    segment = piece[start : start + 3]
                    tokens.append(("▁" if first else "") + segment)
                    first = False
                    start += 3
            else:
                tokens.append("▁" + piece)
    return tokens


def wordpiece_like_tokens(text: str) -> list[str]:
    """Approximate WordPiece segmentation with continuation markers."""
    tokens: list[str] = []
    for unit in _lexical_units(text):
        if re.fullmatch(r"[A-Za-z0-9']+", unit):
            if len(unit) <= 4:
                tokens.append(unit)
                continue
            tokens.append(unit[:4])
            start = 4
            while start < len(unit):
                tokens.append("##" + unit[start : start + 3])
                start += 3
        else:
            tokens.append(unit)
    return tokens


def compare_tokenizer_families(
    texts: list[str],
    *,
    training_corpus: str | None = None,
    num_merges: int = 40,
) -> list[TokenizerComparison]:
    """Compare token counts across BPE, byte-level BPE, SentencePiece, and WordPiece.

    Args:
        texts: Texts to compare.
        training_corpus: Optional corpus for training the BPE tokenizer.
            Defaults to the concatenation of ``texts``.
        num_merges: Number of BPE merge operations.

    Returns:
        Per-text token-count comparison records.
    """
    if not texts:
        return []

    corpus = training_corpus or " ".join(texts)
    bpe = BPETokenizer()
    bpe.train(corpus, num_merges=num_merges)

    comparisons: list[TokenizerComparison] = []
    for text in texts:
        counts = {
            TokenizerFamily.BPE: len(bpe.encode(text)),
            TokenizerFamily.BYTE_BPE: len(byte_bpe_like_tokens(text)),
            TokenizerFamily.SENTENCEPIECE: len(sentencepiece_like_tokens(text)),
            TokenizerFamily.WORDPIECE: len(wordpiece_like_tokens(text)),
        }
        chars_per_token = {family: len(text) / max(count, 1) for family, count in counts.items()}
        comparisons.append(
            TokenizerComparison(
                text=text,
                token_counts=counts,
                chars_per_token=chars_per_token,
            )
        )
    return comparisons
