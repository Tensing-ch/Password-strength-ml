"""Synthetic-yet-realistic password dataset generator for Project #74.

Generates ~18,000 labeled passwords with two distinct targets:
  - strength: 0 (Weak), 1 (Medium), 2 (Strong)
  - breach_risk: 0 (Low/Safe pattern), 1 (High/Breach-prone pattern)

Crucially, every word-based password carries a `family_group` ID tied to its
root word so model training can perform group-aware train/test splitting
(preventing word-family leakage between train and evaluation sets).
"""

from __future__ import annotations

import argparse
import csv
import random
import string
from pathlib import Path

from src.wordlists import (
    COMMON_BREACHED_PASSWORDS,
    COMMON_DICTIONARY_WORDS,
    COMMON_SUFFIXES,
    DICEWARE_WORDS,
    KEYBOARD_SEQUENCES,
    POPULAR_BREACH_ROOTS,
)

SYMBOLS_SIMPLE = "!@#$%&*"
SYMBOLS_FULL = "!@#$%^&*()-_=+[]{}.,?~"
SEPARATORS = ["-", "_", ".", " "]

LEET_SUBS = {
    "a": ["@", "4"],
    "e": ["3"],
    "i": ["1", "!"],
    "o": ["0"],
    "s": ["$", "5"],
    "t": ["7"],
}


def _apply_leet(word: str, rng: random.Random, prob: float = 0.5) -> str:
    out = []
    changed = False
    for ch in word:
        opts = LEET_SUBS.get(ch.lower())
        if opts and rng.random() < prob:
            out.append(rng.choice(opts))
            changed = True
        else:
            out.append(ch)
    if not changed:
        for i, ch in enumerate(out):
            opts = LEET_SUBS.get(ch.lower())
            if opts:
                out[i] = rng.choice(opts)
                break
    return "".join(out)


def _case_variant(word: str, rng: random.Random) -> str:
    mode = rng.random()
    if mode < 0.45:
        return word.lower()
    if mode < 0.85:
        return word.capitalize()
    if mode < 0.95:
        return word.upper()
    return "".join(c.upper() if rng.random() < 0.4 else c.lower() for c in word)


def _random_string(
    rng: random.Random,
    length: int,
    alphabet: str,
    ensure_all: list[str] | None = None,
) -> str:
    chars = []
    if ensure_all:
        for pool in ensure_all:
            chars.append(rng.choice(pool))
    while len(chars) < length:
        chars.append(rng.choice(alphabet))
    rng.shuffle(chars)
    return "".join(chars[:length])


def _random_keyboard_walk(rng: random.Random) -> str:
    base = rng.choice(KEYBOARD_SEQUENCES)
    if rng.random() < 0.35:
        base = base[::-1]
    if len(base) > 4:
        start = rng.randint(0, max(0, len(base) - 4))
        end = min(len(base), start + rng.randint(4, 10))
        sub = base[start:end]
    else:
        sub = base
    suffix = rng.choice(["", "1", "12", "123", "!", "@", "2024", "99", "@123"])
    if rng.random() < 0.35:
        sub = sub.capitalize()
    return f"{sub}{suffix}"


def _build_dataset(seed: int = 42, target_size: int = 18_000) -> list[dict[str, object]]:
    rng = random.Random(seed)
    records: list[dict[str, object]] = []
    seen: set[str] = set()

    word_pool = sorted(set(COMMON_DICTIONARY_WORDS) | set(POPULAR_BREACH_ROOTS))
    breach_roots = list(POPULAR_BREACH_ROOTS)

    def add(pw: str, strength: int, breach_risk: int, category: str, family_group: str) -> bool:
        if not pw or len(pw) < 3 or len(pw) > 64 or pw in seen:
            return False
        seen.add(pw)
        records.append({
            "password": pw,
            "strength": strength,
            "breach_risk": breach_risk,
            "category": category,
            "family_group": family_group,
        })
        return True

    # 1. Include well-known public worst passwords (Weak, High Breach Risk).
    for idx, pw in enumerate(sorted(COMMON_BREACHED_PASSWORDS)):
        add(pw, 0, 1, "known_breached", f"breach_exact_{pw[:4]}_{idx % 40}")

    # Quotas (balanced across Weak / Medium / Strong with rich overlap).
    n_weak = int(target_size * 0.36)
    n_medium = int(target_size * 0.34)
    n_strong = target_size - n_weak - n_medium

    # ---------- WEAK (strength=0) ----------
    weak_attempts = 0
    while sum(1 for r in records if r["strength"] == 0) < n_weak and weak_attempts < n_weak * 10:
        weak_attempts += 1
        bucket = rng.random()

        if bucket < 0.14:
            # Numeric pins, sequential digits, dates
            mode = rng.random()
            if mode < 0.35:
                length = rng.randint(4, 10)
                start = rng.randint(0, 10 - min(length, 6))
                seq = "".join(str((start + i) % 10) for i in range(length))
                if rng.random() < 0.4:
                    seq = seq[::-1]
                add(seq, 0, 1, "numeric_sequence", f"numseq_{seq[:3]}")
            elif mode < 0.70:
                dd = f"{rng.randint(1, 28):02d}"
                mm = f"{rng.randint(1, 12):02d}"
                yyyy = str(rng.randint(1965, 2026))
                pw = rng.choice([f"{dd}{mm}{yyyy}", f"{yyyy}{mm}{dd}", f"{dd}{mm}{yyyy[2:]}", f"{mm}{yyyy}"])
                add(pw, 0, 1, "date_pin", f"date_{yyyy}")
            else:
                length = rng.randint(4, 8)
                pw = "".join(rng.choice(string.digits) for _ in range(length))
                add(pw, 0, 1, "numeric_pin", f"pin_{weak_attempts}")

        elif bucket < 0.28:
            # Keyboard walks
            pw = _random_keyboard_walk(rng)
            add(pw, 0, 1, "keyboard_walk", f"kbd_{pw[:3].lower()}")

        elif bucket < 0.38:
            # Repeated chars or repeated chunks
            if rng.random() < 0.5:
                ch = rng.choice(string.ascii_lowercase + string.digits)
                add(ch * rng.randint(4, 10), 0, 1, "repeated_chars", f"rep_{ch}")
            else:
                chunk_len = rng.randint(2, 4)
                chunk = "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(chunk_len))
                reps = rng.randint(2, 4)
                add(chunk * reps, 0, 1, "repeated_chunk", f"chunk_{chunk[:2]}")

        elif bucket < 0.72:
            # Common root/dictionary word + simple suffix (short/weak)
            root = rng.choice(breach_roots if rng.random() < 0.65 else word_pool)
            styled = _case_variant(root, rng)
            suf = rng.choice(["", "1", "12", "123", "1234", "01", "07", "99", "00", "!", "@", "#", "21", "22", "23", "24", "25", "786"])
            pw = f"{styled}{suf}"
            if len(pw) <= 12:
                add(pw, 0, 1, "common_word_suffix", f"word_{root}")

        elif bucket < 0.88:
            # Simple leetspeak of short common word (still easily cracked by hashcat)
            root = rng.choice(breach_roots if rng.random() < 0.6 else word_pool)
            if len(root) <= 9:
                leet = _apply_leet(root, rng, prob=0.55)
                if rng.random() < 0.4:
                    leet = leet.capitalize()
                suf = rng.choice(["", "1", "!", "123", "99", "@"])
                add(f"{leet}{suf}", 0, 1, "weak_leetspeak", f"word_{root}")

        else:
            # Short random strings (4-7 chars): weak strength; mixed breach risk!
            length = rng.randint(4, 7)
            if rng.random() < 0.55:
                pw = _random_string(rng, length, string.ascii_lowercase + string.digits)
                risk = 1 if length <= 5 else 0
            else:
                pw = _random_string(
                    rng,
                    length,
                    string.ascii_letters + string.digits + SYMBOLS_SIMPLE,
                    [string.ascii_uppercase, string.ascii_lowercase, string.digits],
                )
                risk = 1 if length <= 5 else 0
            add(pw, 0, risk, "short_random", f"srand_{weak_attempts}")

    # ---------- MEDIUM (strength=1) ----------
    medium_attempts = 0
    while sum(1 for r in records if r["strength"] == 1) < n_medium and medium_attempts < n_medium * 10:
        medium_attempts += 1
        bucket = rng.random()

        if bucket < 0.40:
            # Deceptive "complex" passwords: Word + Year/Digits + Symbol (Medium strength, HIGH breach risk!)
            root = rng.choice(breach_roots if rng.random() < 0.55 else word_pool)
            if rng.random() < 0.35:
                styled = _apply_leet(root, rng, prob=0.45)
                if rng.random() < 0.7:
                    styled = styled[0].upper() + styled[1:]
            else:
                styled = root.capitalize() if rng.random() < 0.8 else root.lower()
            sep = rng.choice(["", "@", "#", "_", "!", "."])
            year_or_num = rng.choice([
                str(rng.randint(1985, 2026)),
                "123", "1234", "007", "321", "99", "24", "25", "786",
            ])
            tail = rng.choice(["", "!", "@", "#", "$", "!!", "!@"])
            pw = f"{styled}{sep}{year_or_num}{tail}"
            if 8 <= len(pw) <= 18:
                add(pw, 1, 1, "deceptive_word_complex", f"word_{root}")

        elif bucket < 0.62:
            # Predictable 2-word combo (+ optional digits/year/symbol)
            w1 = rng.choice(word_pool)
            w2 = rng.choice(word_pool)
            if w1 == w2:
                continue
            sep = rng.choice(["", "-", "_", ".", "@"])
            if rng.random() < 0.6:
                w1, w2 = w1.capitalize(), w2.capitalize()
            suf = rng.choice(["", "1", "21", "24", "99", "123", "2024", "2025", "!", "@"])
            pw = f"{w1}{sep}{w2}{suf}"
            if 9 <= len(pw) <= 22:
                # Word combo with year/common suffix -> breach risk 1; slightly rarer clean pair -> mostly 0 or 1
                risk = 1 if (suf in {"1", "123", "2024", "2025", "99", ""} and w1 in breach_roots) else (1 if rng.random() < 0.45 else 0)
                add(pw, 1, risk, "two_word_combo", f"word_{min(w1, w2)}")

        elif bucket < 0.80:
            # Semi-random 8-11 char strings (Medium strength, LOW breach risk!)
            length = rng.randint(8, 11)
            if rng.random() < 0.65:
                pw = _random_string(
                    rng,
                    length,
                    string.ascii_letters + string.digits + SYMBOLS_SIMPLE,
                    [string.ascii_uppercase, string.ascii_lowercase, string.digits, SYMBOLS_SIMPLE],
                )
            else:
                pw = _random_string(
                    rng,
                    length,
                    string.ascii_letters + string.digits,
                    [string.ascii_uppercase, string.ascii_lowercase, string.digits],
                )
            add(pw, 1, 0, "semi_random_medium", f"mrand_{medium_attempts}")

        elif bucket < 0.91:
            # 3-word short passphrase (Medium strength, LOW breach risk)
            words = rng.sample([w for w in DICEWARE_WORDS if len(w) <= 6], 3)
            sep = rng.choice(["-", "_", " ", "."])
            pw = sep.join(words)
            if 11 <= len(pw) <= 20:
                add(pw, 1, 0, "short_passphrase_3w", f"pp3_{sorted(words)[0]}")

        else:
            # Longer lowercase+digit random string (10-13 chars, Medium, Low breach risk)
            length = rng.randint(10, 13)
            pw = _random_string(
                rng,
                length,
                string.ascii_lowercase + string.digits,
                [string.ascii_lowercase, string.digits],
            )
            add(pw, 1, 0, "alnum_lower_medium", f"mlrand_{medium_attempts}")

    # ---------- STRONG (strength=2) ----------
    strong_attempts = 0
    while sum(1 for r in records if r["strength"] == 2) < n_strong and strong_attempts < n_strong * 10:
        strong_attempts += 1
        bucket = rng.random()

        if bucket < 0.42:
            # High-entropy random strings (12-26 chars, full charset)
            length = rng.randint(12, 26)
            pw = _random_string(
                rng,
                length,
                string.ascii_letters + string.digits + SYMBOLS_FULL,
                [string.ascii_uppercase, string.ascii_lowercase, string.digits, SYMBOLS_FULL],
            )
            add(pw, 2, 0, "high_entropy_random", f"hrand_{strong_attempts}")

        elif bucket < 0.72:
            # True Diceware-style passphrase (4-6 words; lowercase-only allowed per NIST 800-63B!)
            k = rng.choice([4, 4, 5, 5, 6])
            words = rng.sample(DICEWARE_WORDS, k)
            sep = rng.choice(SEPARATORS)
            if rng.random() < 0.35:
                words = [w.capitalize() if rng.random() < 0.6 else w for w in words]
            pw = sep.join(words)
            if rng.random() < 0.45:
                pw = f"{pw}{sep}{rng.randint(10, 999)}"
            if len(pw) >= 20:
                add(pw, 2, 0, "diceware_passphrase", f"pp_{sorted(words)[0]}")

        elif bucket < 0.88:
            # Long alphanumeric random strings (14-24 chars, no symbols — NIST length-first strong!)
            length = rng.randint(14, 24)
            pw = _random_string(
                rng,
                length,
                string.ascii_letters + string.digits,
                [string.ascii_uppercase, string.ascii_lowercase, string.digits],
            )
            add(pw, 2, 0, "long_random_alnum", f"larand_{strong_attempts}")

        else:
            # Hybrid strong: random chunks + symbols + word fragment (14-24 chars)
            w = rng.choice(DICEWARE_WORDS)
            if rng.random() < 0.5:
                w = w.capitalize()
            left = _random_string(rng, rng.randint(4, 7), string.ascii_letters + string.digits + SYMBOLS_SIMPLE)
            right = _random_string(rng, rng.randint(4, 7), string.ascii_letters + string.digits + SYMBOLS_SIMPLE)
            sep = rng.choice(["-", "_", "!", "#", ".", ""])
            pw = f"{left}{sep}{w}{sep}{right}"
            if len(pw) >= 14:
                add(pw, 2, 0, "hybrid_strong", f"hyb_{w}")

    rng.shuffle(records)
    return records


def generate_dataset(output_path: Path, seed: int = 42, size: int = 18_000) -> Path:
    records = _build_dataset(seed=seed, target_size=size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["password", "strength", "breach_risk", "category", "family_group"],
        )
        writer.writeheader()
        writer.writerows(records)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate labeled password security dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/passwords_dataset.csv"),
        help="Destination CSV path.",
    )
    parser.add_argument("--size", type=int, default=18_000, help="Approximate row count.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    out = generate_dataset(args.output, seed=args.seed, size=args.size)
    print(f"Dataset generated at {out}")


if __name__ == "__main__":
    main()
