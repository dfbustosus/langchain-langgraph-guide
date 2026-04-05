"""Tests for BPE tokenizer implementation."""

import numpy as np
import pytest

from src.semester_1.module_01_transformers.week_3_inference.tokenization import (
    BPETokenizer,
    TokenizerComparison,
    TokenizerFamily,
    VocabStats,
    analyze_vocabulary,
    byte_bpe_like_tokens,
    byte_pair_counts,
    compare_tokenizer_families,
    merge_pair,
    sentencepiece_like_tokens,
    token_frequency_distribution,
    wordpiece_like_tokens,
)


class TestBytePairCounts:
    """Tests for adjacent pair counting."""

    def test_simple_counts(self) -> None:
        sequences = [["a", "b", "a", "b"]]
        counts = byte_pair_counts(sequences)
        assert counts[("a", "b")] == 2
        assert counts[("b", "a")] == 1

    def test_empty_sequences(self) -> None:
        counts = byte_pair_counts([])
        assert counts == {}

    def test_single_char_word(self) -> None:
        counts = byte_pair_counts([["a"]])
        assert counts == {}

    def test_multiple_words(self) -> None:
        sequences = [["a", "b"], ["a", "b"], ["c", "d"]]
        counts = byte_pair_counts(sequences)
        assert counts[("a", "b")] == 2
        assert counts[("c", "d")] == 1


class TestMergePair:
    """Tests for pair merging."""

    def test_basic_merge(self) -> None:
        sequences = [["a", "b", "c"]]
        merged = merge_pair(sequences, ("a", "b"))
        assert merged == [["ab", "c"]]

    def test_multiple_occurrences(self) -> None:
        sequences = [["a", "b", "a", "b"]]
        merged = merge_pair(sequences, ("a", "b"))
        assert merged == [["ab", "ab"]]

    def test_no_match(self) -> None:
        sequences = [["a", "c", "b"]]
        merged = merge_pair(sequences, ("a", "b"))
        assert merged == [["a", "c", "b"]]

    def test_preserves_unmerged(self) -> None:
        sequences = [["x", "a", "b", "y"]]
        merged = merge_pair(sequences, ("a", "b"))
        assert merged == [["x", "ab", "y"]]


class TestBPETokenizer:
    """Tests for the full BPE tokenizer."""

    @pytest.fixture()
    def corpus(self) -> str:
        return (
            "low low low low low lower lower newest"
            " newest newest newest newest newest widest widest widest"
        )

    @pytest.fixture()
    def tokenizer(self, corpus: str) -> BPETokenizer:
        tok = BPETokenizer()
        tok.train(corpus, num_merges=10)
        return tok

    def test_train_produces_merges(self, tokenizer: BPETokenizer) -> None:
        assert len(tokenizer.merges) == 10

    def test_vocab_non_empty(self, tokenizer: BPETokenizer) -> None:
        assert tokenizer.vocab_size > 0

    def test_encode_returns_ints(self, tokenizer: BPETokenizer) -> None:
        ids = tokenizer.encode("low")
        assert all(isinstance(i, int) for i in ids)
        assert len(ids) >= 1

    def test_roundtrip(self, tokenizer: BPETokenizer) -> None:
        """Encode then decode should recover the original text."""
        text = "low lower newest widest"
        ids = tokenizer.encode(text)
        recovered = tokenizer.decode(ids)
        assert recovered == text

    def test_encode_before_train_raises(self) -> None:
        tok = BPETokenizer()
        with pytest.raises(RuntimeError, match="not been trained"):
            tok.encode("hello")

    def test_compression_ratio_positive(self, tokenizer: BPETokenizer) -> None:
        ratio = tokenizer.compression_ratio("low lower newest widest")
        assert ratio > 0

    def test_more_merges_means_higher_compression(self, corpus: str) -> None:
        tok_few = BPETokenizer()
        tok_few.train(corpus, num_merges=2)
        tok_many = BPETokenizer()
        tok_many.train(corpus, num_merges=15)
        # More merges should generally compress more
        assert tok_many.compression_ratio(corpus) >= tok_few.compression_ratio(corpus)

    def test_merge_rules_are_ordered(self, tokenizer: BPETokenizer) -> None:
        ranks = [m.rank for m in tokenizer.merges]
        assert ranks == list(range(len(ranks)))


class TestAnalyzeVocabulary:
    """Tests for vocabulary statistics."""

    def test_returns_vocab_stats(self) -> None:
        tok = BPETokenizer()
        tok.train("hello world hello world", num_merges=5)
        stats = analyze_vocabulary(tok, "hello world")
        assert isinstance(stats, VocabStats)
        assert stats.vocab_size == tok.vocab_size
        assert stats.num_merges == 5
        assert stats.mean_symbol_length > 0

    def test_single_char_count(self) -> None:
        tok = BPETokenizer()
        tok.train("abc abc", num_merges=2)
        stats = analyze_vocabulary(tok, "abc")
        # Should have at least the base characters
        assert stats.single_char_count >= 1


class TestTokenFrequencyDistribution:
    """Tests for token frequency distribution."""

    def test_sums_to_one(self) -> None:
        tok = BPETokenizer()
        tok.train("hello hello world world world", num_merges=5)
        dist = token_frequency_distribution(tok, "hello hello world world world")
        np.testing.assert_allclose(dist.sum(), 1.0, atol=1e-10)

    def test_shape_matches_vocab(self) -> None:
        tok = BPETokenizer()
        tok.train("test data test data", num_merges=3)
        dist = token_frequency_distribution(tok, "test data")
        assert dist.shape == (tok.vocab_size,)

    def test_all_non_negative(self) -> None:
        tok = BPETokenizer()
        tok.train("alpha beta gamma", num_merges=3)
        dist = token_frequency_distribution(tok, "alpha beta gamma")
        assert np.all(dist >= 0)


class TestTokenizerFamilyComparison:
    """Tests for stylized tokenizer-family comparisons."""

    def test_byte_bpe_like_returns_tokens(self) -> None:
        tokens = byte_bpe_like_tokens("Transformers, tokenizers, and RAG.")
        assert len(tokens) > 0

    def test_sentencepiece_like_marks_word_boundaries(self) -> None:
        tokens = sentencepiece_like_tokens("hello world")
        assert any(token.startswith("▁") for token in tokens)

    def test_wordpiece_like_uses_continuation_marker(self) -> None:
        tokens = wordpiece_like_tokens("tokenization")
        assert any(token.startswith("##") for token in tokens[1:])

    def test_compare_tokenizer_families_returns_records(self) -> None:
        result = compare_tokenizer_families(["hello world", "attention is all you need"])
        assert len(result) == 2
        assert isinstance(result[0], TokenizerComparison)
        assert TokenizerFamily.BPE in result[0].token_counts

    def test_all_counts_positive(self) -> None:
        result = compare_tokenizer_families(["safety-critical evaluation matters"])
        for count in result[0].token_counts.values():
            assert count > 0
