# 🏢 Individual vs Institution Classifier
### JD Mart — JustDial Internship Project | Task 2

[![HuggingFace Space](https://img.shields.io/badge/🤗%20HuggingFace-Space-blue)](https://pridwimnjha-individual-vs-institution-classifier.hf.space)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 📌 Overview

A production-grade hybrid ML system that classifies any JustDial business listing as **Individual** (solo practitioner) or **Institution** (multi-person organisation) — from the business name alone.

Built during the JD Mart internship at **JustDial Ltd** to support catalog enrichment and listing quality at scale.

**Live Demo →** [pridwimnjha-individual-vs-institution-classifier.hf.space](https://pridwimnjha-individual-vs-institution-classifier.hf.space)

---

## 🎯 Problem Statement

JustDial has millions of business listings. Knowing whether a listing is run by one person or a company is critical for:
- Pricing and service tier decisions
- Search ranking and recommendations
- Catalog quality and deduplication
- JD Mart supplier classification

**Core business rule:** A business is *Individual* if removing one specific person collapses it. It is *Institution* if it has a team, a brand, and an independent structure.

---

## 🏗️ System Architecture

```
Input: Business Name
         │
         ▼
┌─────────────────────────┐
│   Layer 1: Rule Layer   │  ← Pvt/Ltd/LLP → Institution 98%
│   (Instant, no ML)      │    & Associates → Institution 95%
└────────────┬────────────┘    Dr./Adv. prefix → Individual 92%
             │ (if no rule fires)
             ▼
┌─────────────────────────┐
│  featurize()            │  ← Extract 15 name features
│  (runs once, shared)    │    has_first_name, has_honorific,
└────────────┬────────────┘    profession_at_end, has_institution_kw...
             │
      ┌──────┴──────┐
      ▼             ▼
┌──────────┐  ┌──────────────────┐
│  Step 4  │  │     Step 5       │
│  BERT    │  │   TF-IDF + LR   │
│ (MiniLM) │  │  (always runs)   │
└────┬─────┘  └───────┬──────────┘
      │               │
      └──────┬────────┘
             ▼
┌─────────────────────────┐
│  Layer 6: Decision      │  ← has_strong_tfidf? → TF-IDF wins
│  Logic                  │    has_no_signal? → BERT wins
└────────────┬────────────┘    both agree? → averaged confidence
             ▼
┌─────────────────────────┐
│  Confidence Check       │  ← conf < 65% → ⚑ Manual Review
└────────────┬────────────┘
             ▼
         Output:
   Individual / Institution
   + Confidence %
   + Model used
   + Review flag
```

---

## 🧠 Models Used

### Layer 2 — BERT (MiniLM Zero-Shot)

| Property | Value |
|---|---|
| Model | `cross-encoder/nli-MiniLM2-L6-H768` |
| Made by | Microsoft |
| Size | 120 MB |
| Parameters | 22 million |
| Task | Natural Language Inference (NLI) |
| Runs | Locally inside HF Space — no API, no token |
| When it activates | Unknown/foreign names (Zhanna, Xavier, Gymmers) |

**How it works:** BERT reads every word in relation to every other word simultaneously. It scores two candidate labels using NLI entailment:
- `"owned and operated by one individual person"`
- `"a company organisation or institution with multiple people"`

The label with higher entailment score wins.

**Why MiniLM and not BERT?**
- Original BERT = 400MB, 110M parameters, 2-3 min load time
- MiniLM = 120MB, 22M parameters, 15s load time
- MiniLM achieves 95% of BERT's accuracy at 30% of the size

### Layer 3 — TF-IDF + Logistic Regression

| Property | Value |
|---|---|
| Word TF-IDF | 3000 features (words + bigrams) |
| Char TF-IDF | 3000 features (2-4 char sequences) |
| Engineered features | 15 hand-crafted name signals |
| Classifier | Logistic Regression (C=0.1, L2, saga) |
| Training data | 55 labeled synthetic business names |
| When it activates | Known Indian names, honorifics, institution keywords |

**Why TF-IDF for Indian names?**
TF-IDF is not pre-trained — it works because we built explicit Indian name lists (`FIRST_NAMES`, `SURNAMES`) and profession word lists as engineered features. For `Raju Electrician`: `has_first_name=1` (−0.622) + `profession_at_end=1` (−0.187) = strong Individual signal in 2ms.

---

## ⚙️ Decision Logic

```python
if has_strong_tfidf:
    # Indian name + honorific/profession/keyword → TF-IDF specialist
    → Use TF-IDF result

elif has_no_signal and bert_conf >= 0.65:
    # No Indian signal → BERT handles foreign/unknown names
    → Use BERT result

elif bert_conf >= 0.70 and bert_label == tfidf_label:
    # Both agree → averaged confidence
    → Average both results

else:
    # Default fallback
    → Use TF-IDF result
```

**Strong TF-IDF signal** = any of:
- `has_honorific` (Dr., Adv., Prof.)
- `has_pvt_ltd` (Pvt, Ltd, LLP)
- `personal_profession_combo` (first name + solo profession)
- `name_start_profession_end` (name at start + job at end)
- `has_first_name AND profession_at_end`
- `has_institution_kw AND tf_conf >= 70%`

---

## 📊 Results

| Model | Accuracy | Notes |
|---|---|---|
| TF-IDF only | ~67% | Fails on foreign names |
| **Hybrid (this system)** | **~85%** | Best of both worlds |
| Fine-tuned BERT (future) | ~92%+ | Needs 2000+ real labeled rows |

### Case-by-case comparison

| Business Name | Before | After | Layer Used |
|---|---|---|---|
| Raju Electrician | Institution 95% ❌ | Individual 74% ✅ | TF-IDF |
| Surbhi Makeup Artist | Institution 88% ❌ | Individual 78% ✅ | TF-IDF |
| Zhanna Makeup Artist | Institution 52% ❌ | Individual 84% ✅ | BERT |
| Apollo Hospital | Institution 74% ✅ | Institution 74% ✅ | TF-IDF |
| Singh & Associates | Institution 91% ✅ | Institution 91% ✅ | Rule Layer |
| Gymmers | Institution 60% ⚑ | Institution 79% ✅ | BERT |

---

## 🚀 Features

- 🔍 **Search box** — type any business name, get instant result
- 🟢 **BERT badge** — shows when MiniLM handled the prediction
- 🔵 **TF-IDF badge** — shows when TF-IDF specialist was used
- 🟡 **Rule badge** — shows when hard rule fired (no ML needed)
- ⚑ **Review flag** — confidence < 65% → flagged for manual check
- 📋 **Signal pills** — explains which name signals were detected
- 🕐 **Search history** — last 10 searches stored in session
- 📖 **Expandable detail** — shows both model predictions and why one was chosen

---

## 🛠️ Tech Stack

```
Frontend:     Streamlit
ML Models:    scikit-learn (TF-IDF + LR), transformers (MiniLM BERT)
Deep Learning:torch==2.5.1+cpu
Deployment:   HuggingFace Spaces (CPU Basic — 16GB RAM)
Language:     Python 3.10+
```

---

## 📁 Project Structure

```
├── app.py                      # Main Streamlit app (hybrid classifier)
├── model_artifacts.pkl         # Trained TF-IDF + LR model (157 KB)
├── requirements.txt            # Dependencies
├── README.md                   # This file
└── Dockerfile                  # HF Spaces container config
```

---

## 🔧 Local Setup

```bash
# 1. Clone the repo
git clone https://huggingface.co/spaces/pridwimnjha/Individual_vs_Institution_Classifier
cd Individual_vs_Institution_Classifier

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

**Note:** First run downloads MiniLM model (~120MB). Subsequent runs use cached model.

---

## 📦 Requirements

```
streamlit
scikit-learn
scipy
pandas
numpy
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.5.1+cpu
transformers==4.57.6
```

---

## 🔍 How BERT Works (in one sentence)

BERT reads every word in relation to every other word simultaneously — so "bank" means something different in "river bank" vs "money bank" — unlike older models that gave every word one fixed meaning forever.

---

## ⚠️ Known Limitations

| Limitation | Impact | Future Fix |
|---|---|---|
| Trained on 55 synthetic rows | TF-IDF may fail on edge cases | Real labeled JustDial data (500+ rows) |
| Foreign names still uncertain | Zhanna: 51-60% confidence | Fine-tune multilingual BERT |
| Single-word brand names | Gymmers, Naturals: uncertain | Real data + category metadata |
| Hindi/Devanagari names | Zero signal | bert-base-multilingual-cased |

---

## 🔮 Future Improvements

- [ ] Collect 500+ real labeled JustDial listings
- [ ] Fine-tune `bert-base-multilingual-cased` on real data
- [ ] Add Hindi/Devanagari business name support
- [ ] Remove hardcoded rules once model has enough real data
- [ ] Nested cross-validation for leak-free evaluation

---

## 👤 Author

**Pridwimn Jha**
Business Analyst Intern — JustDial Ltd (JD Mart)
B.Tech Computer Science & Data Science, NMIMS Mumbai 


---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
