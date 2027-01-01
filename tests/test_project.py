"""Automated tests for Project #74: Password Strength & Breach-Risk ML."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.analyzer import analyze_password, load_artifacts
from src.features import FEATURE_NAMES, extract_features, find_dictionary_matches
from src.security import (
    check_hibp_k_anonymity,
    check_offline_breach,
    estimate_crack_times,
    estimate_effective_entropy,
    generate_passphrase,
    generate_random_password,
    mask_password,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_feature_extraction_edge_cases():
    empty = extract_features("")
    assert set(empty.keys()) == set(FEATURE_NAMES)
    assert all(v == 0.0 for v in empty.values())

    kbd = extract_features("qwerty1234")
    assert kbd["keyboard_walk_ratio"] > 0.4
    assert kbd["sequential_ratio"] >= 0.3

    yr = extract_features("Sunshine2025!")
    assert yr["has_year_pattern"] == 1.0
    assert yr["predictable_shape"] == 1.0

    leet = extract_features("p@ssw0rd!")
    assert leet["leet_sub_count"] >= 2
    assert "password" in find_dictionary_matches("p@ssw0rd!")

    pp = extract_features("copper-lantern-river-maple")
    assert pp["word_count_estimate"] >= 4
    assert pp["separator_count"] == 3
    assert pp["length"] == 26

    uni = extract_features("P@sswörd🔒2026")
    assert uni["non_ascii_count"] == 2
    assert uni["pool_entropy_bits"] > 0


def test_dataset_integrity_and_split_labels():
    csv_path = PROJECT_ROOT / "data" / "passwords_dataset.csv"
    assert csv_path.exists(), "Run `python -m src.train` to generate dataset first."
    df = pd.read_csv(csv_path, keep_default_na=False)
    assert len(df) >= 15_000
    assert {"password", "strength", "breach_risk", "category", "family_group"}.issubset(df.columns)
    assert (df["password"].astype(str).str.len() >= 3).all()
    assert set(df["strength"].unique()) == {0, 1, 2}
    assert set(df["breach_risk"].unique()) == {0, 1}


def test_offline_breach_detection():
    assert check_offline_breach("password").exact_match is True
    assert check_offline_breach("P@ssw0rd!").normalized_match is True
    assert check_offline_breach("dragon2025!").normalized_match is True
    assert check_offline_breach("copper-lantern-river-maple-84").normalized_match is False


def test_hibp_k_anonymity_sends_prefix_only():
    sample = "correct-horse-test-pw"
    digest = hashlib.sha1(sample.encode("utf-8")).hexdigest().upper()
    prefix, suffix = digest[:5], digest[5:]
    fake_body = f"00000000000000000000000000000000000:1\n{suffix}:42\n"
    captured_urls: list[str] = []

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=5.0):
        captured_urls.append(req.full_url)
        return FakeResp(fake_body.encode("utf-8"))

    with patch("src.security.urllib.request.urlopen", side_effect=fake_urlopen):
        res = check_hibp_k_anonymity(sample)

    assert len(captured_urls) == 1
    assert captured_urls[0].endswith(f"/range/{prefix}")
    assert sample not in captured_urls[0]
    assert suffix not in captured_urls[0]
    assert res.checked is True
    assert res.pwned is True
    assert res.breach_count == 42


def test_hibp_offline_error_graceful():
    with patch("src.security.urllib.request.urlopen", side_effect=OSError("no network")):
        res = check_hibp_k_anonymity("example-password")
    assert res.checked is False
    assert res.pwned is False
    assert res.error is not None


def test_entropy_and_crack_time_ordering():
    h_weak = estimate_effective_entropy("123456")
    h_deceptive = estimate_effective_entropy("Sunshine2025!")
    h_strong = estimate_effective_entropy("X7!vQ9#mR2$kL8@w")
    assert h_weak < h_deceptive < h_strong

    ct_weak = estimate_crack_times(h_weak)[-1].seconds
    ct_strong = estimate_crack_times(h_strong)[-1].seconds
    assert ct_weak < 1.0
    assert ct_strong > ct_weak * 1e6


def test_csprng_generators_and_masking():
    pw = generate_random_password(length=20, exclude_ambiguous=True)
    assert len(pw) == 20
    assert not any(c in "O0Il1|`'\"" for c in pw)

    pp = generate_passphrase(num_words=5, separator="-", capitalize=True, add_number=True)
    parts = pp.split("-")
    assert len(parts) == 6
    assert parts[-1].isdigit()

    masked = mask_password("SuperSecret123!")
    assert "Secret" not in masked
    assert masked.startswith("Su")


def test_trained_models_sanity():
    strength_model, breach_model, metrics = load_artifacts()
    assert strength_model is not None
    assert breach_model is not None
    assert metrics["strength"]["models"][metrics["strength"]["best_model"]]["test_macro_f1"] >= 0.85

    weak = analyze_password("123456")
    leet = analyze_password("p@ssw0rd!")
    deceptive = analyze_password("Sunshine2025!")
    short_rand = analyze_password("k9$mP2xQ")
    passphrase = analyze_password("copper-lantern-river-maple")
    strong_rand = analyze_password("X7!vQ9#mR2$kL8@w")

    assert weak.strength_label == "Weak"
    assert weak.breach_risk_tier == "Critical"
    assert leet.strength_label == "Weak"
    assert leet.breach_risk_tier == "Critical"

    # Key cybersecurity property: deceptive Word+Year+! is NOT rated Strong and carries higher breach risk.
    assert deceptive.strength_label in {"Weak", "Medium"}
    assert deceptive.ml_breach_probability > passphrase.ml_breach_probability
    assert deceptive.ml_breach_probability > strong_rand.ml_breach_probability

    # Short random string has lower human-pattern breach risk than a breached word.
    assert short_rand.ml_breach_probability < weak.ml_breach_probability

    assert passphrase.strength_label == "Strong"
    assert passphrase.breach_risk_tier == "Low"
    assert strong_rand.strength_label == "Strong"
    assert strong_rand.breach_risk_tier == "Low"
    assert weak.security_score < deceptive.security_score < strong_rand.security_score


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_streamlit_app_smoke():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
