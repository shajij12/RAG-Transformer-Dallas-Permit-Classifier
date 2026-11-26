# RAG-Enhanced Transformer Classification for Dallas Building Permit Construction Costs

**Course:** AI 595 - Research Literature and Techniques (Portfolio Project)  
**Name:** Shaji Joseph
**CWID-5:** 94653 
**Institution:** East Texas A&M University - Commerce   

---

## Project Overview

This project classifies City of Dallas building permits into five construction
cost categories using a unified pipeline of Transformer based tabular classifiers
and a Retrieval Augmented Generation (RAG) module for context-aware permit retrieval.

---

## Research Questions

1. Does SAINT (intersample attention across permit records) produce more accurate
   cost classifications than TabTransformer (feature only attention) on the
   Dallas Building Permit dataset?

2. Which permit features drive cost class predictions, as identified by
   SHAP (SHapley Additive exPlanations) applied to both Transformer models?

3. Can a RAG pipeline retrieve contextually relevant historical permits and
   generate grounded cost class predictions, as evaluated by RAGAS
   (Faithfulness, Answer Relevancy, Context Precision, Context Recall)?

---

## Models

| Model | Accuracy | F1 (Weighted) |
|-------|----------|---------------|
| XGBoost (Classical Baseline) | 56.93% | 0.5654 |
| SAINT | 54.81% | 0.5482 |
| TabTransformer | 52.33% | 0.5247 |
| Logistic Regression | 42.60% | 0.4030 |

**Cost Classes:** Very Low / Low / Medium / High / Very High (equal frequency bins)

---

## Dataset

Download the City of Dallas Building Permit dataset from:  
https://www.dallasopendata.com/Services/Building-Permits/e7gq-4sah

Save as: `data/raw/Building_Permit.xlsb`

- Total records: 114,940
- Building (BU) permits used: 41,443
- Records with known construction cost: 36,134
- Split: 65% train | 15% validation | 20% test

---

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/shajij12/RAG-Transformer-Dallas-Permit-Classifier.git
cd RAG-Transformer-Dallas-Permit-Classifier

# 2. Create and activate the conda environment
conda env create -f environment.yml
conda activate capstone

# 3. Clone the SAINT repository
git clone https://github.com/somepago/saint.git saint_repo

# 4. Install the capstone package
pip install -e .

# Download the dataset (see Dataset section above) and save as:
#    data/raw/Building_Permit.xlsb
```

---

## Run Notebooks in Order

| # | Notebook | Description |
|---|----------|-------------|
| 1 | `notebooks/eda.ipynb` | Exploratory data analysis |
| 2 | `notebooks/Classical_Baseline.ipynb` | Classical ML models (standalone) |
| 3 | `notebooks/TabTransformer.ipynb` | TabTransformer + SHAP — saves model + encoders |
| 4 | `notebooks/SAINT.ipynb` | SAINT + SHAP — saves model + encoders |
| 5 | `notebooks/RAG.ipynb` | RAG pipeline — requires steps 3 & 4 |
| 6 | `notebooks/RAGAS.ipynb` | RAGAS evaluation — requires steps 3, 4 & 5 |

> **Note:** Start Ollama before running RAG.ipynb or RAGAS.ipynb: `ollama serve`

---

## Project Structure

```
├── data/
│   └── raw/                     # Dataset (not tracked — download separately)
│       └── Building_Permit.xlsb
├── figures/                     # Generated plots (not tracked)
├── models/                      # Saved model checkpoints (not tracked)
├── notebooks/
│   ├── eda.ipynb                # Exploratory data analysis
│   ├── Classical_Baseline.ipynb # Classical ML models (baseline)
│   ├── TabTransformer.ipynb     # TabTransformer + SHAP
│   ├── SAINT.ipynb              # SAINT + SHAP
│   ├── RAG.ipynb                # RAG pipeline
│   └── RAGAS.ipynb              # RAGAS evaluation
├── results/
│   ├── metrics/                 # Model evaluation metrics
│   ├── ragas/                   # RAGAS evaluation outputs
│   ├── shap/                    # SHAP plots
│   └── ragas_scores.csv         # Final RAGAS scores
├── src/capstone/
│   ├── config.py                # Constants and paths
│   ├── preprocessing.py         # Data loading and cleaning
│   ├── encode.py                # Feature encoding
│   └── GUI.py                   # RAG pipeline GUI
├── tests/                       # Test placeholder
├── environment.yml              # Conda environment
├── LICENSE
└── README.md
```

---

## Key Findings

- **SAINT outperforms TabTransformer** by 2.48% accuracy and 2.29 macro F1 points — intersample attention provides a real edge  
  on permit data
- **Top predictors**: ACTIVITY type and LOG_SQFT dominate across all models (XGBoost, SAINT SHAP, TabTransformer SHAP)
- **Medium class** is hardest to classify in every model due to cost overlap with adjacent classes
- **Binary flags** (EXPRESSPLANREVIEW, REVIEWTYPE) contribute near-zero importance — confirmed by both XGBoost and SHAP
- **RAG pipeline** achieves an average RAGAS score of 0.6601 across 15 test queries

---

## RAGAS Evaluation (RAG Pipeline)

| Metric | Score |
|--------|-------|
| Faithfulness | 0.4544 |
| Answer Relevancy | 0.7416 |
| Context Precision | 0.8759 |
| Context Recall | 0.5683 |
| **Average** | **0.6601** |

*Evaluated using Ollama llama3.2 (local), all-MiniLM-L6-v2 embeddings, top_k=5, 15 test queries*

---

## Tech Stack

- Python 3.11, PyTorch 2.5.1
- TabTransformer, SAINT (tab-transformer-pytorch)
- XGBoost, scikit-learn
- FAISS, Sentence Transformers (all-MiniLM-L6-v2)
- LangChain, Ollama (llama3.2)
- RAGAS 0.1.21, SHAP