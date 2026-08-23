"""Tests for reference metrics — deterministic, no network."""

from __future__ import annotations

import pytest

from llm_eval.metrics import exact_match, f1_score, fuzzy_ratio, rouge_l


class TestExactMatch:
    def test_identical(self) -> None:
        assert exact_match("hello world", "hello world") == 1.0

    def test_case_and_punct_insensitive(self) -> None:
        assert exact_match("Hello, World!", "hello world") == 1.0

    def test_article_stripping(self) -> None:
        assert exact_match("The Eiffel Tower", "eiffel tower") == 1.0

    def test_mismatch(self) -> None:
        assert exact_match("Paris", "London") == 0.0

    def test_empty_both(self) -> None:
        assert exact_match("", "") == 1.0


class TestF1Score:
    def test_full_overlap_after_article_strip(self) -> None:
        # Normalization strips "the" so both sides reduce to ["quick", "brown", "fox"].
        assert f1_score("the quick brown fox", "quick brown fox") == 1.0

    def test_partial_overlap(self) -> None:
        # 2 common tokens out of 3 pred, 2 ref → precision=2/3, recall=1 → F1 = 0.8
        assert f1_score("quick brown fox", "quick brown") == pytest.approx(0.8, abs=0.01)

    def test_no_overlap(self) -> None:
        assert f1_score("apple banana", "cherry date") == 0.0

    def test_empty_prediction(self) -> None:
        assert f1_score("", "cherry date") == 0.0

    def test_identical(self) -> None:
        assert f1_score("machine learning", "machine learning") == 1.0

    def test_partial(self) -> None:
        # 1 token in common out of 2 pred, 2 ref → precision=0.5, recall=0.5, F1=0.5
        assert f1_score("cat dog", "cat bird") == pytest.approx(0.5)


class TestRougeL:
    def test_identical(self) -> None:
        assert rouge_l("the cat sat", "the cat sat") == pytest.approx(1.0)

    def test_no_overlap(self) -> None:
        assert rouge_l("apple", "banana") == 0.0

    def test_subsequence(self) -> None:
        # LCS of ["cat", "sat", "on"] and ["cat", "on", "mat"] is ["cat", "on"] → length 2
        assert rouge_l("cat sat on", "cat on mat") > 0.5


class TestFuzzyRatio:
    def test_identical(self) -> None:
        assert fuzzy_ratio("hello", "hello") == 1.0

    def test_bounded(self) -> None:
        r = fuzzy_ratio("hello world", "hello wrld")
        assert 0.0 <= r <= 1.0
        assert r > 0.9  # single char diff → high similarity

    def test_disjoint(self) -> None:
        assert fuzzy_ratio("abc", "xyz") < 0.5
