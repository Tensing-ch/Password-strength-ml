"""Unified password analysis & explainability service for Project #74."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.features import extract_features, find_dictionary_matches
from src.security import (
    CrackTimeEstimate,
    HIBPCheckResult,
    OfflineBreachCheck,
    check_hibp_k_anonymity,
    check_offline_breach,
    estimate_crack_times,
    estimate_effective_entropy,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
STRENGTH_LABELS = ("Weak", "Medium", "Strong")


@dataclass(frozen=True)
class SignalItem:
    title: str
    detail: str
    impact: str  # "positive", "warning", "negative"


@dataclass(frozen=True)
class PasswordAnalysis:
    password_length: int
    strength_label: str
    strength_index: int
    strength_probabilities: dict[str, float]
    ml_breach_probability: float
    combined_breach_risk_pct: float
    breach_risk_tier: str
    security_score: int
    effective_entropy_bits: float
    pool_entropy_bits: float
    shannon_entropy: float
    offline_breach: OfflineBreachCheck
    hibp_result: HIBPCheckResult | None
    crack_times: list[CrackTimeEstimate]
    detected_words: list[str]
    patterns_detected: list[str]
    signals: list[SignalItem]
    suggestions: list[str]
    features: dict[str, float]
    breach_model_available: bool
    override_note: str | None


@lru_cache(maxsize=2)
def load_artifacts(models_dir: str = str(MODELS_DIR)) -> tuple[object, object | None, dict]:
    import joblib

    mdir = Path(models_dir)
    strength_path = mdir / "strength_model.joblib"
    breach_path = mdir / "breach_model.joblib"
    metrics_path = mdir / "metrics.json"

    if not strength_path.exists():
        raise FileNotFoundError(
            f"Trained strength model not found at {strength_path}. Run `python -m src.train` first."
        )

    strength_model = joblib.load(strength_path)
    breach_model = joblib.load(breach_path) if breach_path.exists() else None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    return strength_model, breach_model, metrics


def _risk_tier(risk_pct: float) -> str:
    if risk_pct >= 80.0:
        return "Critical"
    if risk_pct >= 55.0:
        return "High"
    if risk_pct >= 30.0:
        return "Moderate"
    return "Low"


def _detect_patterns(feats: dict[str, float], offline: OfflineBreachCheck, detected_words: list[str]) -> list[str]:
    tags: list[str] = []
    if offline.exact_match:
        tags.append("Known Breached Password")
    elif offline.normalized_match:
        tags.append("Leaked Word Variant")
    if feats["keyboard_walk_ratio"] >= 0.25:
        tags.append("Keyboard Walk")
    if feats["sequential_ratio"] >= 0.25:
        tags.append("Sequential Characters")
    if feats["repeat_chunk_ratio"] >= 0.35 or feats["max_char_run"] >= 3:
        tags.append("Repeated Pattern")
    if feats["has_year_pattern"] > 0:
        tags.append("Year Pattern")
    elif feats["has_date_pattern"] > 0:
        tags.append("Date-like Digits")
    if feats["predictable_shape"] > 0:
        tags.append("Word + Digits/Symbol")
    if feats["leet_sub_count"] >= 1:
        tags.append("Leetspeak Substitution")
    if feats["has_common_suffix"] > 0 and feats["length"] <= 18:
        tags.append("Common Suffix")
    if feats["word_count_estimate"] >= 4 and feats["separator_count"] >= 2 and feats["length"] >= 20:
        tags.append("Multi-word Passphrase")
    elif detected_words and feats["dict_word_coverage"] >= 0.45 and feats["length"] < 18:
        tags.append("Dictionary Word Heavy")
    if not tags and feats["length"] >= 14 and feats["shannon_entropy"] >= 3.3:
        tags.append("High-Entropy Random")
    return tags


def _build_signals_and_suggestions(
    feats: dict[str, float],
    offline: OfflineBreachCheck,
    hibp: HIBPCheckResult | None,
    detected_words: list[str],
    effective_entropy: float,
    ml_breach_pct: float,
) -> tuple[list[SignalItem], list[str]]:
    signals: list[SignalItem] = []
    suggestions: list[str] = []
    n = int(feats["length"])
    is_passphrase = feats["word_count_estimate"] >= 4 and feats["separator_count"] >= 2 and n >= 20

    # Breach hits
    if hibp and hibp.checked and hibp.pwned:
        signals.append(SignalItem(
            "Found in live breach corpus (HIBP)",
            f"Matched {hibp.breach_count:,} known exposures via k-anonymity SHA-1 prefix check.",
            "negative",
        ))
        suggestions.append("Stop using this password immediately — it already appears in public breaches.")
    if offline.exact_match:
        signals.append(SignalItem(
            "Known common password",
            offline.similarity_reason or "Appears in the bundled common-breach list.",
            "negative",
        ))
        suggestions.append("Replace with a 4–6 word random passphrase or a 16+ character random password.")
    elif offline.normalized_match:
        signals.append(SignalItem(
            "Normalized breach-word match",
            offline.similarity_reason or "Derived from a commonly breached base word.",
            "negative",
        ))
        suggestions.append("Avoid building passwords around famous/common words with simple digits or symbol swaps.")

    # Length
    if n >= 16:
        signals.append(SignalItem("Strong length", f"{n} characters exceeds modern NIST length guidelines.", "positive"))
    elif n >= 12:
        signals.append(SignalItem("Good length", f"{n} characters offers solid baseline resistance if unpredictable.", "positive"))
    elif n >= 8:
        signals.append(SignalItem("Borderline length", f"{n} characters is the minimum floor and vulnerable if patterned.", "warning"))
        suggestions.append("Increase length to at least 14–16 characters (or 4+ unrelated words).")
    else:
        signals.append(SignalItem("Too short", f"Only {n} characters — fast to brute-force on modern GPUs.", "negative"))
        suggestions.append("Use at least 12–16 characters; short strings fail quickly regardless of symbols.")

    # Entropy & diversity
    if is_passphrase:
        signals.append(SignalItem(
            "Multi-word passphrase structure",
            f"Detected ~{int(feats['word_count_estimate'])} separated words spanning {n} characters.",
            "positive",
        ))
    elif feats["char_classes_count"] >= 4 and feats["unique_ratio"] >= 0.7:
        signals.append(SignalItem(
            "Rich character diversity",
            f"Uses all 4 character classes with {int(feats['unique_chars'])} unique characters.",
            "positive",
        ))
    elif feats["char_classes_count"] <= 2 and n < 16:
        signals.append(SignalItem(
            "Limited character variety",
            f"Only {int(feats['char_classes_count'])} character class(es) used.",
            "warning",
        ))
        suggestions.append("Mix uppercase, lowercase, digits, and symbols — or switch to a longer multi-word passphrase.")

    # Attackable human patterns
    if feats["keyboard_walk_ratio"] >= 0.25:
        signals.append(SignalItem(
            "Keyboard walk detected",
            "Contains adjacent keyboard sequences (e.g., qwerty, asdf, 1qaz) attackers test first.",
            "negative",
        ))
        suggestions.append("Eliminate keyboard row/column runs like 'qwerty' or 'asdf'.")
    if feats["sequential_ratio"] >= 0.25:
        signals.append(SignalItem(
            "Sequential run detected",
            "Contains ascending/descending runs such as '1234', 'abcd', or '987'.",
            "negative",
        ))
        suggestions.append("Avoid ordered runs of letters or digits.")
    if feats["max_char_run"] >= 3 or feats["repeat_chunk_ratio"] >= 0.35:
        signals.append(SignalItem(
            "Repeated characters or chunks",
            "Repetition dramatically shrinks the effective search space.",
            "warning",
        ))
        suggestions.append("Remove repeated characters (e.g., 'aaa') or duplicated chunks (e.g., 'abcabc').")
    if feats["has_year_pattern"] > 0:
        signals.append(SignalItem(
            "Contains a calendar year",
            "Years (1950–2039) are heavily prioritized in rule-based cracking wordlists.",
            "warning",
        ))
        suggestions.append("Avoid appending birth years or recent years like 2024/2025/2026.")
    elif feats["has_date_pattern"] > 0:
        signals.append(SignalItem(
            "Date-like digit block",
            "Numeric segment matches a DDMM/MMDD date pattern.",
            "warning",
        ))
        suggestions.append("Replace date-like digits with unpredictable random numbers or extra words.")
    if feats["predictable_shape"] > 0:
        signals.append(SignalItem(
            "Predictable 'Word123!' structure",
            "Capitalized word followed by digits/symbols is the #1 pattern cracked by hashcat rules.",
            "negative",
        ))
        suggestions.append("Move beyond a single capitalized word with trailing numbers/symbols.")
    if feats["leet_sub_count"] >= 1 and not offline.exact_match:
        signals.append(SignalItem(
            "Predictable leetspeak substitutions",
            f"Detected {int(feats['leet_sub_count'])} common substitution(s) (e.g., @→a, 0→o, 3→e); crackers automate these.",
            "warning",
        ))
        suggestions.append("Do not rely on simple '@'/'0'/'3' substitutions to protect a common word.")
    if detected_words and not is_passphrase and feats["dict_word_coverage"] >= 0.5:
        preview = ", ".join(detected_words[:3])
        signals.append(SignalItem(
            "Dictionary word exposure",
            f"Covers {feats['dict_word_coverage'] * 100:.0f}% of the password ({preview}).",
            "warning" if n >= 12 else "negative",
        ))
        if not any("word" in s.lower() for s in suggestions):
            suggestions.append("Combine 4+ unrelated random words instead of mutating one or two words.")

    if effective_entropy >= 65 and ml_breach_pct < 30 and not offline.normalized_match:
        signals.append(SignalItem(
            "High effective entropy",
            f"Estimated {effective_entropy:.1f} bits of attacker-realistic entropy.",
            "positive",
        ))
    elif effective_entropy < 36 and not suggestions:
        suggestions.append("Aim for at least 60+ bits of effective entropy using length and randomness.")

    if not suggestions:
        suggestions.append("Great hygiene — store it in a password manager and enable MFA/passkeys where supported.")
        suggestions.append("Never reuse this password across multiple websites.")

    # Deduplicate suggestions while keeping order.
    deduped = list(dict.fromkeys(suggestions))
    return signals, deduped


def analyze_password(
    password: str,
    check_hibp: bool = False,
    models_dir: str = str(MODELS_DIR),
) -> PasswordAnalysis:
    """Run full ML strength classification, breach-risk estimation, and explainability."""
    pw = "" if password is None else str(password)
    feats = extract_features(pw)
    offline = check_offline_breach(pw)
    detected_words = find_dictionary_matches(pw)
    hibp = check_hibp_k_anonymity(pw) if (check_hibp and pw) else None

    if not pw:
        return PasswordAnalysis(
            password_length=0,
            strength_label="Weak",
            strength_index=0,
            strength_probabilities={"Weak": 1.0, "Medium": 0.0, "Strong": 0.0},
            ml_breach_probability=1.0,
            combined_breach_risk_pct=100.0,
            breach_risk_tier="Critical",
            security_score=0,
            effective_entropy_bits=0.0,
            pool_entropy_bits=0.0,
            shannon_entropy=0.0,
            offline_breach=offline,
            hibp_result=hibp,
            crack_times=estimate_crack_times(0.0),
            detected_words=[],
            patterns_detected=[],
            signals=[SignalItem("Empty password", "Enter a password to analyze.", "negative")],
            suggestions=["Enter a password or generate one in the Generator tab."],
            features=feats,
            breach_model_available=True,
            override_note=None,
        )

    strength_model, breach_model, _ = load_artifacts(models_dir)
    proba = strength_model.predict_proba([pw])[0]
    s_probs = {STRENGTH_LABELS[i]: float(proba[i]) for i in range(3)}
    s_idx = int(proba.argmax())
    s_label = STRENGTH_LABELS[s_idx]

    if breach_model is not None:
        ml_breach_prob = float(breach_model.predict_proba([pw])[0][1])
        breach_model_available = True
    else:
        # Fallback if retrained on an external CSV without breach labels.
        ml_breach_prob = float(min(1.0, s_probs["Weak"] * 0.95 + s_probs["Medium"] * 0.35))
        breach_model_available = False

    combined_risk = ml_breach_prob * 100.0
    override_note: str | None = None

    # Deterministic safety guardrails kept explicitly separate from raw ML probabilities.
    if hibp and hibp.checked and hibp.pwned:
        combined_risk = max(combined_risk, 98.0)
        s_idx = 0
        s_label = "Weak"
        override_note = f"Live HIBP breach override: observed {hibp.breach_count:,} times in public leaks."
    elif offline.exact_match:
        combined_risk = max(combined_risk, 96.0)
        s_idx = 0
        s_label = "Weak"
        override_note = "Offline breach-list override: exact match to a well-known leaked password."
    elif offline.normalized_match:
        combined_risk = max(combined_risk, 82.0)
        if s_idx == 2:
            s_idx = 1
            s_label = "Medium"
        override_note = f"Offline breach-list caution: {offline.similarity_reason}."

    effective_entropy = estimate_effective_entropy(pw, features=feats, offline_breach=offline)
    crack_times = estimate_crack_times(effective_entropy)

    # Unified 0–100 security score blending calibrated ML strength expectation and breach risk.
    ml_strength_expected = (s_probs["Medium"] * 52.0) + (s_probs["Strong"] * 96.0) + (s_probs["Weak"] * 8.0)
    raw_score = (0.60 * ml_strength_expected) + (0.40 * (100.0 - combined_risk))
    if hibp and hibp.checked and hibp.pwned:
        raw_score = min(raw_score, 12.0)
    elif offline.exact_match:
        raw_score = min(raw_score, 15.0)
    elif offline.normalized_match:
        raw_score = min(raw_score, 42.0)
    security_score = int(max(0, min(100, round(raw_score))))

    patterns = _detect_patterns(feats, offline, detected_words)
    signals, suggestions = _build_signals_and_suggestions(
        feats=feats,
        offline=offline,
        hibp=hibp,
        detected_words=detected_words,
        effective_entropy=effective_entropy,
        ml_breach_pct=ml_breach_prob * 100.0,
    )

    return PasswordAnalysis(
        password_length=int(feats["length"]),
        strength_label=s_label,
        strength_index=s_idx,
        strength_probabilities=s_probs,
        ml_breach_probability=ml_breach_prob,
        combined_breach_risk_pct=round(combined_risk, 1),
        breach_risk_tier=_risk_tier(combined_risk),
        security_score=security_score,
        effective_entropy_bits=round(effective_entropy, 1),
        pool_entropy_bits=round(feats["pool_entropy_bits"], 1),
        shannon_entropy=round(feats["shannon_entropy"], 2),
        offline_breach=offline,
        hibp_result=hibp,
        crack_times=crack_times,
        detected_words=detected_words,
        patterns_detected=patterns,
        signals=signals,
        suggestions=suggestions,
        features=feats,
        breach_model_available=breach_model_available,
        override_note=override_note,
    )
