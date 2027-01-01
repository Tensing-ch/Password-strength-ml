"""Feature engineering and scikit-learn transformer for password security ML."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from src.wordlists import (
    COMMON_SUFFIXES,
    DICTIONARY_SET,
    KEYBOARD_SEQUENCES,
    LEET_MAP,
)

# Precompute reverse keyboard sequences and 3-gram walk set for fast lookup.
_KEYBOARD_3GRAMS: frozenset[str] = frozenset(
    seq[i : i + 3]
    for raw in KEYBOARD_SEQUENCES
    for seq in (raw, raw[::-1])
    for i in range(len(seq) - 2)
)

_YEAR_RE = re.compile(r"(?:19[5-9]\d|20[0-3]\d)")
_DATE_RE = re.compile(
    r"(?:(?:0[1-9]|[12]\d|3[01])(?:0[1-9]|1[0-2])|(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))"
)
_PREDICTABLE_SHAPE_RE = re.compile(r"^[A-Z][a-z]{3,}(?:[@#$!._-])?\d{1,4}[!@#$%^&*]*$")
_TRAILING_DIGITS_RE = re.compile(r"(\d+[!@#$%^&*]*)$")
_COMMON_SUFFIX_SET: frozenset[str] = frozenset(s for s in COMMON_SUFFIXES if len(s) >= 2)
_SEPARATORS = frozenset(" -_./\\|:,;")
_WORD_SPLIT_RE = re.compile(r"[\s\-_./\\|:,;]+")
_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)")
_SPECIAL_RE = re.compile(r"[^a-zA-Z0-9]")

FEATURE_NAMES: tuple[str, ...] = (
    "length",
    "log_length",
    "upper_count",
    "lower_count",
    "digit_count",
    "special_count",
    "upper_ratio",
    "lower_ratio",
    "digit_ratio",
    "special_ratio",
    "unique_chars",
    "unique_ratio",
    "char_classes_count",
    "shannon_entropy",
    "total_shannon_bits",
    "pool_entropy_bits",
    "max_char_run",
    "max_alpha_run",
    "max_digit_run",
    "max_special_run",
    "sequential_ratio",
    "keyboard_walk_ratio",
    "repeat_chunk_ratio",
    "has_year_pattern",
    "has_date_pattern",
    "predictable_shape",
    "has_common_suffix",
    "leet_sub_count",
    "leet_sub_ratio",
    "dict_word_coverage",
    "longest_dict_word_ratio",
    "word_count_estimate",
    "separator_count",
    "class_transition_ratio",
    "unique_bigram_ratio",
    "non_ascii_count",
    "digit_tail_ratio",
    "diversity_balance",
)

FEATURE_LABELS: dict[str, str] = {
    "length": "Length",
    "log_length": "Log Length",
    "upper_count": "Uppercase Count",
    "lower_count": "Lowercase Count",
    "digit_count": "Digit Count",
    "special_count": "Special Char Count",
    "upper_ratio": "Uppercase Ratio",
    "lower_ratio": "Lowercase Ratio",
    "digit_ratio": "Digit Ratio",
    "special_ratio": "Special Char Ratio",
    "unique_chars": "Unique Characters",
    "unique_ratio": "Uniqueness Ratio",
    "char_classes_count": "Character Classes (0–4)",
    "shannon_entropy": "Shannon Entropy (bits/char)",
    "total_shannon_bits": "Total Shannon Entropy (bits)",
    "pool_entropy_bits": "Pool Entropy (bits)",
    "max_char_run": "Longest Identical Run",
    "max_alpha_run": "Longest Letter Run",
    "max_digit_run": "Longest Digit Run",
    "max_special_run": "Longest Special Run",
    "sequential_ratio": "Sequential Pattern Ratio",
    "keyboard_walk_ratio": "Keyboard Walk Ratio",
    "repeat_chunk_ratio": "Repeated Substring Ratio",
    "has_year_pattern": "Year Pattern (1950–2039)",
    "has_date_pattern": "Date Pattern (DDMM/MMDD)",
    "predictable_shape": "Word+Digits/Symbol Shape",
    "has_common_suffix": "Common Trailing Suffix",
    "leet_sub_count": "Leetspeak Substitutions",
    "leet_sub_ratio": "Leetspeak Ratio",
    "dict_word_coverage": "Dictionary Word Coverage",
    "longest_dict_word_ratio": "Longest Dict Word Ratio",
    "word_count_estimate": "Estimated Word Count",
    "separator_count": "Separator Count",
    "class_transition_ratio": "Class Transition Ratio",
    "unique_bigram_ratio": "Unique Bigram Ratio",
    "non_ascii_count": "Non-ASCII Characters",
    "digit_tail_ratio": "Trailing Digit Ratio",
    "diversity_balance": "Character Class Balance",
}


def deleet_text(password: str) -> tuple[str, int]:
    """Normalize common leetspeak substitutions to lowercase letters.

    Returns (normalized_text, substitution_count).
    """
    out: list[str] = []
    subs = 0
    lower_pw = password.lower()
    for ch in lower_pw:
        mapped = LEET_MAP.get(ch)
        if mapped is not None:
            out.append(mapped)
            subs += 1
        else:
            out.append(ch)
    return "".join(out), subs


def _shannon_entropy(password: str) -> float:
    if not password:
        return 0.0
    counts = Counter(password)
    length = len(password)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _charset_pool_size(password: str) -> int:
    pool = 0
    if any(c.islower() and c.isascii() for c in password):
        pool += 26
    if any(c.isupper() and c.isascii() for c in password):
        pool += 26
    if any(c.isdigit() and c.isascii() for c in password):
        pool += 10
    if any((not c.isalnum()) and c.isascii() for c in password):
        pool += 33
    if any(not c.isascii() for c in password):
        pool += 64
    return pool


def _char_class(ch: str) -> int:
    if ch.islower():
        return 0
    if ch.isupper():
        return 1
    if ch.isdigit():
        return 2
    return 3


def _longest_identical_run(password: str) -> int:
    if not password:
        return 0
    best = 1
    cur = 1
    for i in range(1, len(password)):
        if password[i] == password[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def _longest_class_runs(password: str) -> tuple[int, int, int]:
    best_a = best_d = best_s = 0
    cur_a = cur_d = cur_s = 0
    for ch in password:
        if ch.isalpha():
            cur_a += 1
            cur_d = cur_s = 0
            best_a = max(best_a, cur_a)
        elif ch.isdigit():
            cur_d += 1
            cur_a = cur_s = 0
            best_d = max(best_d, cur_d)
        else:
            cur_s += 1
            cur_a = cur_d = 0
            best_s = max(best_s, cur_s)
    return best_a, best_d, best_s


def _sequential_ratio(password: str) -> float:
    n = len(password)
    if n < 3:
        return 0.0
    lower = password.lower()
    matched = [False] * n
    for i in range(n - 2):
        a, b, c = ord(lower[i]), ord(lower[i + 1]), ord(lower[i + 2])
        if (lower[i : i + 3].isalnum()) and ((b - a == 1 and c - b == 1) or (b - a == -1 and c - b == -1)):
            matched[i] = matched[i + 1] = matched[i + 2] = True
    return sum(matched) / n


def _keyboard_walk_ratio(password: str) -> float:
    n = len(password)
    if n < 3:
        return 0.0
    lower = password.lower()
    matched = [False] * n
    for i in range(n - 2):
        if lower[i : i + 3] in _KEYBOARD_3GRAMS:
            matched[i] = matched[i + 1] = matched[i + 2] = True
    return sum(matched) / n


def _repeat_chunk_ratio(password: str) -> float:
    n = len(password)
    if n < 4:
        return 0.0
    lower = password.lower()
    matched = 0
    for size in range(2, min(n // 2, 10) + 1):
        i = 0
        while i + 2 * size <= n:
            if lower[i : i + size] == lower[i + size : i + 2 * size]:
                matched = max(matched, 2 * size)
                i += size
            else:
                i += 1
    return min(1.0, matched / n)


def find_dictionary_matches(password: str) -> list[str]:
    """Find non-overlapping dictionary words (length >= 4) inside de-leeted text."""
    if not password:
        return []
    deleet, _ = deleet_text(password)
    # Keep alphabetic runs separated by non-letters so we match real tokens cleanly.
    alpha_segments = re.findall(r"[a-z]+", deleet)
    found: list[str] = []
    for seg in alpha_segments:
        i = 0
        m = len(seg)
        while i < m:
            matched_word = ""
            max_len = min(m - i, 12)
            for L in range(max_len, 3, -1):
                cand = seg[i : i + L]
                if cand in DICTIONARY_SET:
                    matched_word = cand
                    break
            if matched_word:
                found.append(matched_word)
                i += len(matched_word)
            else:
                i += 1
    return found


def _estimate_word_count(password: str, dict_matches: list[str]) -> int:
    if not password:
        return 0
    parts = [p for p in _WORD_SPLIT_RE.split(password) if len(re.sub(r"[^a-zA-Z]", "", p)) >= 3]
    if len(parts) >= 2:
        return len(parts)
    camel_parts = [p for p in _CAMEL_RE.findall(password) if len(p) >= 3]
    if len(camel_parts) >= 2 and len(dict_matches) >= 2:
        return max(len(camel_parts), len(dict_matches))
    return max(len(dict_matches), 1 if any(c.isalpha() for c in password) else 0)


def _has_common_suffix(password: str) -> int:
    lower = password.lower()
    if len(lower) <= 3:
        return 0
    for L in (5, 4, 3, 2):
        if len(lower) > L and lower[-L:] in _COMMON_SUFFIX_SET:
            return 1
    return 0


def _leet_only_inside_word(password: str, raw_subs: int) -> int:
    """Count leetspeak chars when flanked by letters (or word-like context) to avoid overcounting random passwords."""
    if raw_subs == 0:
        return 0
    lower = password.lower()
    n = len(lower)
    contextual = 0
    for i, ch in enumerate(lower):
        if ch in LEET_MAP:
            left_alpha = i > 0 and lower[i - 1].isalpha()
            right_alpha = i + 1 < n and lower[i + 1].isalpha()
            if left_alpha and right_alpha:
                contextual += 1
            elif (left_alpha or right_alpha) and ch in "@$!":
                contextual += 1
    return contextual


def extract_features(password: str) -> dict[str, float]:
    """Compute all 38 interpretable cybersecurity features for a single password."""
    pw = "" if password is None else str(password)
    n = len(pw)
    if n == 0:
        return {name: 0.0 for name in FEATURE_NAMES}

    upper = sum(1 for c in pw if c.isupper())
    lower = sum(1 for c in pw if c.islower())
    digit = sum(1 for c in pw if c.isdigit())
    special = len(_SPECIAL_RE.findall(pw))
    non_ascii = sum(1 for c in pw if not c.isascii())
    unique = len(set(pw))

    classes = sum(1 for cnt in (upper, lower, digit, special) if cnt > 0)
    shannon = _shannon_entropy(pw)
    pool = _charset_pool_size(pw)
    pool_entropy = n * math.log2(pool) if pool > 1 else 0.0

    max_char_run = _longest_identical_run(pw)
    max_alpha_run, max_digit_run, max_special_run = _longest_class_runs(pw)

    seq_ratio = _sequential_ratio(pw)
    kbd_ratio = _keyboard_walk_ratio(pw)
    rep_ratio = _repeat_chunk_ratio(pw)

    has_year = 1.0 if _YEAR_RE.search(pw) else 0.0
    has_date = 1.0 if (not has_year and _DATE_RE.search(pw) and n <= 16) else 0.0
    predictable_shape = 1.0 if _PREDICTABLE_SHAPE_RE.match(pw) else 0.0
    common_suffix = float(_has_common_suffix(pw))

    _, raw_leet_subs = deleet_text(pw)
    leet_subs = _leet_only_inside_word(pw, raw_leet_subs)
    dict_matches = find_dictionary_matches(pw)
    covered_chars = sum(len(w) for w in dict_matches)
    dict_coverage = min(1.0, covered_chars / n)
    longest_dict_ratio = (max((len(w) for w in dict_matches), default=0)) / n
    word_count = _estimate_word_count(pw, dict_matches)
    sep_count = sum(1 for c in pw if c in _SEPARATORS)

    if n > 1:
        transitions = sum(
            1 for i in range(1, n) if _char_class(pw[i]) != _char_class(pw[i - 1])
        )
        trans_ratio = transitions / (n - 1)
        bigrams = [pw[i : i + 2] for i in range(n - 1)]
        unique_bigram_ratio = len(set(bigrams)) / len(bigrams)
    else:
        trans_ratio = 0.0
        unique_bigram_ratio = 0.0

    tail_match = _TRAILING_DIGITS_RE.search(pw)
    digit_tail_ratio = (len(tail_match.group(1)) / n) if tail_match else 0.0

    # Balance across character classes (1.0 when evenly mixed across present classes).
    ratios = [upper / n, lower / n, digit / n, special / n]
    max_ratio = max(ratios)
    diversity_balance = max(0.0, 1.0 - max_ratio) if classes > 1 else 0.0

    return {
        "length": float(n),
        "log_length": math.log1p(n),
        "upper_count": float(upper),
        "lower_count": float(lower),
        "digit_count": float(digit),
        "special_count": float(special),
        "upper_ratio": upper / n,
        "lower_ratio": lower / n,
        "digit_ratio": digit / n,
        "special_ratio": special / n,
        "unique_chars": float(unique),
        "unique_ratio": unique / n,
        "char_classes_count": float(classes),
        "shannon_entropy": shannon,
        "total_shannon_bits": shannon * n,
        "pool_entropy_bits": pool_entropy,
        "max_char_run": float(max_char_run),
        "max_alpha_run": float(max_alpha_run),
        "max_digit_run": float(max_digit_run),
        "max_special_run": float(max_special_run),
        "sequential_ratio": seq_ratio,
        "keyboard_walk_ratio": kbd_ratio,
        "repeat_chunk_ratio": rep_ratio,
        "has_year_pattern": has_year,
        "has_date_pattern": has_date,
        "predictable_shape": predictable_shape,
        "has_common_suffix": common_suffix,
        "leet_sub_count": float(leet_subs),
        "leet_sub_ratio": leet_subs / n,
        "dict_word_coverage": dict_coverage,
        "longest_dict_word_ratio": longest_dict_ratio,
        "word_count_estimate": float(word_count),
        "separator_count": float(sep_count),
        "class_transition_ratio": trans_ratio,
        "unique_bigram_ratio": unique_bigram_ratio,
        "non_ascii_count": float(non_ascii),
        "digit_tail_ratio": digit_tail_ratio,
        "diversity_balance": diversity_balance,
    }


def extract_feature_matrix(passwords: Iterable[str]) -> np.ndarray:
    """Convert an iterable of passwords into a 2D float32 numpy array."""
    rows = []
    for pw in passwords:
        feats = extract_features(pw)
        rows.append([feats[name] for name in FEATURE_NAMES])
    return np.asarray(rows, dtype=np.float32)


class PasswordFeatureExtractor(BaseEstimator, TransformerMixin):
    """Picklable scikit-learn transformer yielding handcrafted password features."""

    def fit(self, X: Iterable[str], y=None):
        self.n_features_in_ = len(FEATURE_NAMES)
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        return extract_feature_matrix(X)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(FEATURE_NAMES, dtype=object)
