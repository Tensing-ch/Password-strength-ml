# PassGuard ML — Password Strength Classification and Breach-Risk Estimation

 **Domain:** Cybersecurity / Machine Learning · **Core Stack:** `scikit-learn`, `Streamlit`

PassGuard ML is an end-to-end, privacy-first machine learning system and interactive Streamlit dashboard that performs **dual-task password security analysis**:

1. **Password Strength Classification** (`Weak` / `Medium` / `Strong`) with calibrated class probabilities.
2. **Breach-Risk Estimation** (continuous 0–100% probability and risk tier: `Low`, `Moderate`, `High`, `Critical`) trained separately to catch deceptive human patterns such as `Sunshine2025!` or `P@ssw0rd2025!` that naive regex checkers incorrectly label *Strong*.

> **Privacy Guarantee:** All ML inference runs locally in memory. Passwords are never logged, persisted, or transmitted. The optional Have I Been Pwned (HIBP) check is disabled by default and uses strict **k-anonymity** (SHA-1 locally; only the first 5 hex characters are sent).

---

## Key Features

- **38 Engineered Cybersecurity Features + Char N-gram TF-IDF:** Length, class counts/ratios/balance/transitions, Shannon & charset-pool entropy, longest runs, sequential runs (`123`, `abc`), QWERTY keyboard walks (rows/diagonals forward & reverse), repeated substrings, year/date detectors, `Word123!` shape, common trailing suffixes, contextual leetspeak count, de-leeted dictionary word coverage, word count & separator count (to distinguish NIST-aligned Diceware passphrases from mutated single words).
- **Group-Aware Anti-Leakage Validation:** Every word-based password carries a `family_group` tied to its root word (`GroupShuffleSplit` + 5-fold `StratifiedGroupKFold`) so no mutation of a training word appears in the test set.
- **Model Comparison & Probability Calibration:** Compares `LogisticRegression (Hybrid)`, `RandomForest`, `HistGradientBoosting`, and `MLPClassifier`, saving confusion matrices, ROC/PR/calibration curves, and held-out permutation feature importances.
- **Explainable Analysis & Crack-Time Estimator:** Displays plain-language security signals, actionable upgrade suggestions, detected pattern tags, and heuristic crack-time estimates across three attack scenarios (online rate-limited, slow hash Argon2/bcrypt, fast GPU SHA-256/MD5) using pattern-discounted effective entropy.
- **Transparent Guardrails:** Clearly separates raw ML probabilities from deterministic offline breach-list hits and optional live HIBP k-anonymity overrides.
- **CSPRNG Generator & Masked Batch Audit:** Generate Diceware passphrases or high-entropy random passwords using Python's `secrets` module, and audit `.csv`/`.txt` batches in memory with masked exports.

---

## Project Structure

```text
Password-security-ml/
├── .streamlit/
│   └── config.toml                 # Clean light-slate Streamlit theme & XSRF settings
├── data/
│   └── passwords_dataset.csv       # Generated 18,000-row labeled dataset with family_group
├── models/
│   ├── strength_model.joblib       # Best strength classifier pipeline (raw string -> proba)
│   ├── breach_model.joblib         # Best calibrated breach-risk pipeline
│   └── metrics.json                # Full CV/test metrics, curves & feature importances
├── reports/
│   ├── strength_model_comparison.png
│   ├── strength_confusion_matrix.png
│   ├── breach_roc_and_calibration.png
│   └── feature_importances.png
├── src/
│   ├── wordlists.py                # Public worst-password list, dictionary, Diceware words
│   ├── features.py                 # 38-feature extractor + scikit-learn Transformer
│   ├── security.py                 # Effective entropy, crack time, offline/HIBP check, CSPRNG
│   ├── generate_dataset.py         # Realistic dual-task dataset generator with family groups
│   ├── train.py                    # Training, CV, calibration, artifact & figure generation
│   └── analyzer.py                 # Unified inference & explainability service
├── tests/
│   └── test_project.py             # Unit, ML sanity, k-anonymity & Streamlit AppTest checks
├── app.py                          # 5-tab interactive Streamlit dashboard
├── pyproject.toml                  # Pytest configuration
└── requirements.txt
```

---

## Quick Start

### 1. Activate the environment & install dependencies (if setting up fresh)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Streamlit web dashboard

```bash
.venv/bin/streamlit run app.py
```

### 3. Re-generate data & retrain models (optional)

```bash
.venv/bin/python -m src.train
```

To retrain using an external public dataset (e.g., Kaggle Password Strength CSV containing `password,strength` with labels `0, 1, 2`):

```bash
.venv/bin/python -m src.train --input-csv path/to/kaggle_passwords.csv
```

*(If the external CSV omits `breach_risk`, the strength classifier is still trained and saved cleanly, and breach estimation gracefully falls back to strength probabilities + offline/HIBP checks.)*

### 4. Run automated tests

```bash
.venv/bin/python -m pytest -v
```

---

## Measured Model Performance (Group-Aware Split)

- **Dataset:** `18,000` passwords (`6,480` Weak · `6,120` Medium · `5,400` Strong; `8,843` Low Breach Risk · `9,157` High Breach Risk)
- **Split:** `14,391` train / `3,609` held-out test across `11,247` root-word family groups (`2,250` unseen test groups)

### Strength Classification (`Weak` / `Medium` / `Strong`)

| Model | 5-Fold Group CV Macro F1 | Test Accuracy | Test Macro F1 | ROC-AUC (OvR) | Test Log Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Hybrid) | 0.9892 ± 0.0028 | 0.9911 | 0.9915 | 0.9997 | 0.0265 |
| **Random Forest (Selected)** | **0.9956 ± 0.0006** | **0.9970** | **0.9971** | **1.0000** | **0.0157** |
| HistGradientBoosting | 0.9949 ± 0.0011 | 0.9972 | 0.9973 | 0.9999 | 0.0118 |
| MLP Neural Net | 0.9927 ± 0.0021 | 0.9961 | 0.9963 | 1.0000 | 0.0127 |

### Breach-Risk Estimation (Binary Probability)

| Model | 5-Fold Group CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Test Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Hybrid) | 0.9957 ± 0.0007 | 0.9955 | 0.9959 | 0.9567 | 0.0272 |
| Random Forest | 0.9964 ± 0.0005 | 0.9958 | 0.9962 | 0.9540 | 0.0259 |
| **HistGradientBoosting (Selected, Calibrated)** | **0.9965 ± 0.0005** | **0.9960** | **0.9963** | **0.9537** | **0.0238** *(raw: 0.0240)* |

---

## Sample Predictions

| Password | Strength | Score | ML Breach Risk | Tier | Effective Entropy | GPU Crack Est. |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `123456` | Weak | 5/100 | 99.9% | Critical | 4.0 bits | Instant (< 1 ms) |
| `p@ssw0rd!` | Weak | 6/100 | 99.7% | Critical | 15.8 bits | Instant (< 1 ms) |
| `Sunshine2025!` | Medium | 31/100 | 99.4% | Critical | 16.5 bits | Instant (< 1 ms) |
| `P@ssw0rd2025!` | Medium | 32/100 | 99.6% | Critical | 20.5 bits | Instant (< 1 ms) |
| `k9$mP2xQ` | Medium | 71/100 | 0.7% | Low | 33.4 bits | Instant (< 1 second) |
| `correct horse battery staple` | Strong | 96/100 | 0.2% | Low | 106.7 bits | 207.6 trillion years |
| `copper-lantern-river-maple` | Strong | 98/100 | 0.1% | Low | 82.2 bits | 8.7 million years |
| `X7!vQ9#mR2$kL8@w` | Strong | 98/100 | 0.2% | Low | 85.9 bits | 114.4 million years |

---

## Evaluation Figures

![Strength Model Comparison](reports/strength_model_comparison.png)
![Breach-Risk ROC and Calibration](reports/breach_roc_and_calibration.png)

---

## Limitations & Responsible Use

- The bundled dataset is synthetically generated from publicly documented password patterns and ordinary English words; no private leaked credentials are stored. Because real-world distributions are noisier, high CV/test metrics reflect clean separation on the bundled corpus and should be re-validated when retraining on real breach datasets (e.g., RockYou / Kaggle).
- The bundled offline dictionary (~1,000 common words, minimum token length 4) does not catch very short 3-letter words (e.g., `dog`, `cat`, `rex`) inside concatenated strings like `MyDogRex1997!`; plugging in a larger dictionary or Bloom filter addresses this.
- PassGuard ML is a security assessment and educational tool — real production authentication systems must pair strong user passwords with Argon2id hashing, MFA/passkeys, and rate limiting.
