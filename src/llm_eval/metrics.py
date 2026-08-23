"""Reference-based metrics: exact match, token F1, ROUGE-L, fuzzy ratio.

These are the cheap, deterministic metrics. For subjective judgment, use LLMJudge.
"""

from __future__ import annotations

import re
import string
from collections import Counter

from rapidfuzz import fuzz

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _normalize(text: str) -> str:
    """SQuAD-style normalization: lowercase, strip punctuation and articles, collapse spaces."""
    text = text.lower()
    text = text.translate(_PUNCT_TABLE)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def exact_match(prediction: str, reference: str) -> float:
    """1.0 if normalized strings match exactly, else 0.0."""
    return 1.0 if _normalize(prediction) == _normalize(reference) else 0.0


def _tokenize(text: str) -> list[str]:
    return _normalize(text).split()


def f1_score(prediction: str, reference: str) -> float:
    """Token-level F1 (SQuAD-style)."""
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)

    common = Counter(pred_tokens) & Counter(ref_tokens)
    n_common = sum(common.values())
    if n_common == 0:
        return 0.0

    precision = n_common / len(pred_tokens)
    recall = n_common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def fuzzy_ratio(prediction: str, reference: str) -> float:
    """Normalized Levenshtein-based similarity in [0, 1]."""
    return fuzz.ratio(prediction, reference) / 100.0


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Longest common subsequence length (dynamic programming)."""
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def rouge_l(prediction: str, reference: str, beta: float = 1.2) -> float:
    """ROUGE-L F-measure. Beta weights recall higher (default matches original paper)."""
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    lcs = _lcs_length(pred_tokens, ref_tokens)
    if lcs == 0:
        return 0.0

    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    beta_sq = beta * beta
    return ((1 + beta_sq) * precision * recall) / (recall + beta_sq * precision)
