"""Security helpers: effective entropy, crack-time estimation, offline breach check,
optional k-anonymity HIBP check, and CSPRNG password/passphrase generator.
"""

from __future__ import annotations

import hashlib
import math
import re
import secrets
import string
import urllib.error
import urllib.request
from dataclasses import dataclass

from src.features import deleet_text, extract_features, find_dictionary_matches
from src.wordlists import COMMON_BREACHED_PASSWORDS, DICEWARE_WORDS

# Attack throughput assumptions (guesses per second).
ATTACK_SCENARIOS: tuple[tuple[str, float, str], ...] = (
    ("Online (rate-limited)", 10.0, "Throttled web login / MFA-less API"),
    ("Offline (slow hash: Argon2/bcrypt)", 10_000.0, "Properly salted & stretched hash dump"),
    ("Offline (fast hash: GPU SHA-256/MD5)", 10_000_000_000.0, "Unsalted/weak hash cracked on GPU rig"),
)

_HIBP_RANGE_URL = "https://api.pwnedpasswords.com/range/{prefix}"
_AMBIGUOUS_CHARS = frozenset("O0Il1|`'\"")


@dataclass(frozen=True)
class OfflineBreachCheck:
    exact_match: bool
    normalized_match: bool
    matched_token: str | None
    similarity_reason: str | None


@dataclass(frozen=True)
class HIBPCheckResult:
    checked: bool
    pwned: bool
    breach_count: int
    error: str | None = None
    prefix_sent: str | None = None


@dataclass(frozen=True)
class CrackTimeEstimate:
    scenario: str
    guesses_per_second: float
    description: str
    seconds: float
    human_readable: str


def check_offline_breach(password: str) -> OfflineBreachCheck:
    """Check password against the bundled offline list of well-known leaked passwords."""
    if not password:
        return OfflineBreachCheck(False, False, None, None)

    lower = password.lower()
    if lower in COMMON_BREACHED_PASSWORDS:
        return OfflineBreachCheck(
            exact_match=True,
            normalized_match=True,
            matched_token=lower,
            similarity_reason="Exact match in offline common-breached password list",
        )

    # Trim outer non-alphanumeric punctuation first so trailing '!' doesn't de-leet to 'i'.
    edge_trimmed = re.sub(r"^[^a-z0-9@$]+|[^a-z0-9@$]+$", "", lower)
    trimmed_deleet, _ = deleet_text(edge_trimmed)
    trimmed_alpha = re.sub(r"[^a-z]+", "", trimmed_deleet)
    # Also strip trailing digits after punctuation trimming (handles 'P@ssw0rd2025!').
    core_no_edge_digits = re.sub(r"^[^a-z@$]+|[^a-z]+$", "", re.sub(r"\d+$", "", edge_trimmed))
    core_deleet, _ = deleet_text(core_no_edge_digits)
    core_alpha = re.sub(r"[^a-z]+", "", core_deleet)
    # Fallback fully de-leeted string and symbol-stripped alphanumeric string.
    deleet, _ = deleet_text(lower)
    stripped_alnum = re.sub(r"[^a-z0-9]+", "", lower)

    if edge_trimmed in COMMON_BREACHED_PASSWORDS or stripped_alnum in COMMON_BREACHED_PASSWORDS:
        token = edge_trimmed if edge_trimmed in COMMON_BREACHED_PASSWORDS else stripped_alnum
        return OfflineBreachCheck(
            exact_match=False,
            normalized_match=True,
            matched_token=token,
            similarity_reason="Matches a known breached password after stripping symbols",
        )

    if trimmed_deleet in COMMON_BREACHED_PASSWORDS or deleet in COMMON_BREACHED_PASSWORDS:
        token = trimmed_deleet if trimmed_deleet in COMMON_BREACHED_PASSWORDS else deleet
        return OfflineBreachCheck(
            exact_match=False,
            normalized_match=True,
            matched_token=token,
            similarity_reason="Leetspeak variant of a known breached password",
        )

    # Flag short-to-medium mutations built directly around a known leaked password + suffix.
    if len(password) <= 18:
        for cand in (trimmed_alpha, core_alpha):
            if len(cand) >= 4 and cand in COMMON_BREACHED_PASSWORDS:
                return OfflineBreachCheck(
                    exact_match=False,
                    normalized_match=True,
                    matched_token=cand,
                    similarity_reason=(
                        f"Base word '{cand}' is a known breached password with simple mutations"
                    ),
                )

    return OfflineBreachCheck(False, False, None, None)


def check_hibp_k_anonymity(password: str, timeout: float = 5.0) -> HIBPCheckResult:
    """Query Have I Been Pwned Pwned Passwords API using k-anonymity.

    Only the first 5 hex characters of the SHA-1 hash are transmitted over HTTPS.
    The plaintext password and full hash never leave the machine.
    """
    if not password:
        return HIBPCheckResult(checked=False, pwned=False, breach_count=0, error="Empty password")

    sha1 = hashlib.sha1(password.encode("utf-8")).hexdigest().upper()
    prefix, suffix = sha1[:5], sha1[5:]

    req = urllib.request.Request(
        _HIBP_RANGE_URL.format(prefix=prefix),
        headers={
            "User-Agent": "PasswordSecurityML-Project74/1.0",
            "Add-Padding": "true",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="ignore")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return HIBPCheckResult(
            checked=False,
            pwned=False,
            breach_count=0,
            error=f"Offline or unreachable HIBP service: {exc}",
            prefix_sent=prefix,
        )

    for line in body.splitlines():
        if ":" not in line:
            continue
        cand_suffix, count_str = line.split(":", 1)
        if cand_suffix.strip().upper() == suffix:
            try:
                count = int(count_str.strip())
            except ValueError:
                count = 0
            return HIBPCheckResult(
                checked=True,
                pwned=count > 0,
                breach_count=count,
                prefix_sent=prefix,
            )

    return HIBPCheckResult(checked=True, pwned=False, breach_count=0, prefix_sent=prefix)


def estimate_effective_entropy(
    password: str,
    features: dict[str, float] | None = None,
    offline_breach: OfflineBreachCheck | None = None,
) -> float:
    """Estimate attacker-realistic effective entropy (bits), discounting human patterns.

    Unlike naive `L * log2(charset)`, this penalizes dictionary roots, keyboard walks,
    repeated runs, years, and leetspeak mutations — closer to how real crackers attack.
    """
    if not password:
        return 0.0

    feats = features if features is not None else extract_features(password)
    breach = offline_breach if offline_breach is not None else check_offline_breach(password)
    n = int(feats["length"])

    if breach.exact_match:
        return min(10.0, feats["pool_entropy_bits"] * 0.2)

    pool_bits = feats["pool_entropy_bits"]
    shannon_bits = feats["total_shannon_bits"]
    # Blend pool & Shannon entropy conservatively; pool overstates repeated chars.
    entropy = min(pool_bits, shannon_bits * 1.35 + 4.0)

    dict_matches = find_dictionary_matches(password)
    word_count = int(feats["word_count_estimate"])
    is_multi_word_passphrase = (
        word_count >= 3 and (feats["separator_count"] >= 2 or n >= 18) and feats["dict_word_coverage"] >= 0.55
    )

    if is_multi_word_passphrase:
        # Diceware-like passphrases gain ~10-11 bits per independent common word + bonus for extras.
        non_alpha_extra = max(0.0, n - sum(len(w) for w in dict_matches) - feats["separator_count"])
        diceware_bits = word_count * 10.5 + non_alpha_extra * 3.0
        if feats["upper_count"] > 0 and feats["lower_count"] > 0:
            diceware_bits += 2.0
        entropy = max(entropy * 0.65, diceware_bits)
        if breach.normalized_match:
            entropy = min(entropy, 40.0)
    else:
        # Heavy discount for single-word + mutation patterns.
        coverage = feats["dict_word_coverage"]
        if coverage > 0.3:
            entropy *= max(0.35, 1.0 - 0.55 * coverage)
        if breach.normalized_match:
            entropy = min(entropy, 26.0 + max(0, n - 8) * 1.5)

    # Pattern penalties.
    if feats["keyboard_walk_ratio"] > 0:
        entropy *= max(0.35, 1.0 - 0.65 * feats["keyboard_walk_ratio"])
    if feats["sequential_ratio"] > 0:
        entropy *= max(0.4, 1.0 - 0.6 * feats["sequential_ratio"])
    if feats["repeat_chunk_ratio"] > 0:
        entropy *= max(0.4, 1.0 - 0.55 * feats["repeat_chunk_ratio"])
    if feats["max_char_run"] >= 3:
        entropy *= max(0.45, 1.0 - 0.1 * (feats["max_char_run"] - 2))
    if feats["has_year_pattern"] > 0:
        entropy -= 6.0
    elif feats["has_date_pattern"] > 0:
        entropy -= 4.0
    if feats["predictable_shape"] > 0:
        entropy -= 7.0
    if feats["has_common_suffix"] > 0:
        entropy -= 4.0
    if feats["leet_sub_count"] > 0:
        entropy -= min(6.0, feats["leet_sub_count"] * 1.5)

    # Floor at small positive entropy if non-empty.
    return max(2.0, min(160.0, entropy))


def format_duration(seconds: float) -> str:
    """Format crack-time duration in clear human units."""
    if seconds < 1e-3:
        return "Instant (< 1 ms)"
    if seconds < 1.0:
        return "Instant (< 1 second)"
    minute = 60.0
    hour = 3600.0
    day = 86_400.0
    year = 365.25 * day

    if seconds < minute:
        return f"{seconds:.1f} seconds"
    if seconds < hour:
        return f"{seconds / minute:.1f} minutes"
    if seconds < day:
        return f"{seconds / hour:.1f} hours"
    if seconds < 30 * day:
        return f"{seconds / day:.1f} days"
    if seconds < year:
        return f"{seconds / (30 * day):.1f} months"
    years = seconds / year
    if years < 1_000:
        return f"{years:.1f} years"
    if years < 1_000_000:
        return f"{years / 1_000:.1f} thousand years"
    if years < 1_000_000_000:
        return f"{years / 1_000_000:.1f} million years"
    if years < 1_000_000_000_000:
        return f"{years / 1_000_000_000:.1f} billion years"
    if years < 1e15:
        return f"{years / 1e12:.1f} trillion years"
    return "Centuries+ (astronomical)"


def estimate_crack_times(effective_entropy_bits: float) -> list[CrackTimeEstimate]:
    """Estimate average guesses (2^(H-1)) divided by attack throughput."""
    # Cap exponent to prevent float overflow while staying astronomical.
    log2_guesses = max(0.0, min(160.0, effective_entropy_bits - 1.0))
    results: list[CrackTimeEstimate] = []
    for scenario, gps, desc in ATTACK_SCENARIOS:
        seconds = math.pow(2.0, log2_guesses) / gps if log2_guesses < 120 else 1e30
        results.append(
            CrackTimeEstimate(
                scenario=scenario,
                guesses_per_second=gps,
                description=desc,
                seconds=seconds,
                human_readable=format_duration(seconds),
            )
        )
    return results


def generate_random_password(
    length: int = 16,
    use_upper: bool = True,
    use_lower: bool = True,
    use_digits: bool = True,
    use_symbols: bool = True,
    exclude_ambiguous: bool = False,
) -> str:
    """Generate a cryptographically strong random password using `secrets`."""
    length = max(8, min(64, int(length)))
    pools: list[str] = []
    if use_lower:
        pools.append(string.ascii_lowercase)
    if use_upper:
        pools.append(string.ascii_uppercase)
    if use_digits:
        pools.append(string.digits)
    if use_symbols:
        pools.append("!@#$%^&*-_=+?.")
    if not pools:
        pools.append(string.ascii_lowercase)

    if exclude_ambiguous:
        pools = ["".join(c for c in p if c not in _AMBIGUOUS_CHARS) for p in pools]
        pools = [p for p in pools if p]
        if not pools:
            pools = [string.ascii_lowercase]

    full_pool = "".join(pools)
    # Guarantee at least one character from each enabled class (when length permits).
    chars = [secrets.choice(p) for p in pools[:length]]
    chars.extend(secrets.choice(full_pool) for _ in range(length - len(chars)))
    # Fisher-Yates shuffle via secrets.
    for i in range(len(chars) - 1, 0, -1):
        j = secrets.randbelow(i + 1)
        chars[i], chars[j] = chars[j], chars[i]
    return "".join(chars)


def generate_passphrase(
    num_words: int = 5,
    separator: str = "-",
    capitalize: bool = False,
    add_number: bool = True,
) -> str:
    """Generate a memorable Diceware-style passphrase using `secrets`."""
    num_words = max(3, min(8, int(num_words)))
    chosen = [secrets.choice(DICEWARE_WORDS) for _ in range(num_words)]
    if capitalize:
        chosen = [w.capitalize() for w in chosen]
    phrase = separator.join(chosen)
    if add_number:
        phrase = f"{phrase}{separator}{secrets.randbelow(90) + 10}"
    return phrase


def mask_password(password: str) -> str:
    """Mask a password safely for batch reporting without exposing secrets."""
    if not password:
        return ""
    n = len(password)
    if n <= 3:
        return "*" * n
    if n <= 6:
        return f"{password[0]}{'*' * (n - 2)}{password[-1]}"
    return f"{password[:2]}{'*' * min(8, n - 3)}{password[-1]} ({n} chars)"
