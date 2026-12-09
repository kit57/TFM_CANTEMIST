# Automatic ICD-O Coding of Spanish Oncology Reports with Transformers

**Master's thesis (TFM) · Máster Universitario en Tecnologías del Lenguaje, UNED · 2021**

Fine-tuning and comparing BERT-family transformers for **multi-label clinical coding**: given a Spanish
oncology clinical case, predict which of **623 tumour-morphology codes** (eCIE-O-3.1, the Spanish edition of
ICD-O-3) apply to it. Built on the [CANTEMIST](https://temu.bsc.es/cantemist/) shared task (IberLEF 2020,
Barcelona Supercomputing Center).

> **TL;DR** — Multilingual BERT reached a **micro ROC-AUC of 0.86** on a held-out set of 250 clinical
> cases, outperforming RoBERTa-base (0.75) and a Spanish biomedical BERT pretrained on SciELO (0.70).

---

## Why it matters

Hospitals code every tumour diagnosis manually so it can feed cancer registries, epidemiology and
billing. It is slow, specialised work, and with hundreds of possible codes, a model that ranks the likely
ones can save coders a lot of time. Spanish clinical text adds difficulty: most pretrained language models
are trained on English, and medical Spanish is full of abbreviations and domain vocabulary.

## Data

| Split | Documents | Use |
|---|---|---|
| CANTEMIST train + dev-1 | 751 clinical cases (4,142 code annotations) | training (75 / 25 split) |
| CANTEMIST dev-2 | 250 clinical cases | evaluation |

- **623 distinct codes** → a 623-dimensional multi-hot target per document (`MultiLabelBinarizer`).
- Highly imbalanced: a few morphology codes are very frequent; most appear only a handful of times.
- The dataset is not included in this repo. Download it from
  [Zenodo / the CANTEMIST site](https://temu.bsc.es/cantemist/) and place it under `./dataset/`.

## Approach

```
clinical case (.txt) ──► tokenizer (≤200 sub-tokens) ──► pretrained encoder ──► [CLS] ──► Linear(768→623) ──► sigmoid ──► per-code probability
```

- **Models compared** (same head, same training recipe):

  | Notebook | Checkpoint | Pretraining |
  |---|---|---|
  | `BETO_uncased_unclean_COLAB.ipynb`, `Bert_uncased_unclean_COLAB.ipynb` | `bert-base-multilingual-uncased` | Wikipedia, 100+ languages |
  | `RoBERTa_unclean_COLAB.ipynb` | `roberta-base` | English web text |
  | `Bert_Scielo_cased_unclean_COLAB.ipynb` | BERT pretrained on SciELO (Spanish) | Spanish biomedical articles |

- **Training:** PyTorch + Hugging Face `transformers` on a Google Colab GPU. Binary cross-entropy over the
  sigmoid outputs, RMSprop, learning rate 3e-5 with 10% linear warm-up, batch size 32, 3–4 epochs.
- **Sequence length:** 200 sub-tokens, because GPU memory on Colab was the constraint (see *Limitations*).
- *"unclean"* = raw text with no extra preprocessing beyond the tokenizer.

## Results

Micro-averaged ROC-AUC on the 250-document evaluation set (`results/`):

| Model | Micro ROC-AUC |
|---|---|
| **Multilingual BERT (uncased)** | **0.858** |
| RoBERTa-base | 0.755 |
| BERT-SciELO (Spanish biomedical) | 0.698 |

Later runs in the notebooks reached 0.918 (multilingual BERT) and 0.866 (RoBERTa), with the same ranking.

**Takeaways**

- A general **multilingual** model beat a model pretrained on Spanish biomedical text. One likely cause is
  that the SciELO model is *cased*, but it was run with a lower-casing tokenizer, so its vocabulary was not
  used as intended.
- English-only RoBERTa still learned useful signal from Spanish text, but clearly less than a model that had
  seen Spanish during pretraining.

## Limitations and what I would do differently

Going back to this project with more experience, these are the issues I would fix first:

- **Thresholded metrics are unreliable.** In `evaluation()`, F1, recall and Jaccard are reported from the
  *last* evaluation batch only, and the 0.5 threshold is applied to raw logits instead of sigmoid
  probabilities. That is why F1 is identical (0.437) across models in the logs. ROC-AUC is computed over the
  full evaluation set from the raw scores and is unaffected, which is why it is the metric reported above.
  The official CANTEMIST metric is **MAP** (mean average precision over ranked codes). `nlp_utils.py` already
  contains an implementation adapted from the official evaluation library, and it should be the headline
  number.
- **Truncation at 200 tokens.** Clinical cases are often much longer, so codes mentioned late in a document
  are invisible to the model. `nlp_utils.py` includes a sentence-split fragmenting strategy
  (`ss_fragment_greedy` + `max_fragment_prediction`) that splits each document into fragments and takes
  the maximum probability per code across fragments. Wiring that into training is the obvious next step.
- **Class imbalance.** Most of the 623 codes are rare. Weighted BCE or focal loss would help, and so would
  reporting per-frequency-bucket scores.
- **Today** I would also benchmark Spanish clinical models (e.g. RoBERTa-biomedical-clinical-es) and an
  LLM-based retrieve-and-rank approach against this fine-tuned baseline.

## Repository structure

```
├── BETO_uncased_unclean_COLAB.ipynb      # multilingual BERT (uncased) – fine-tuning + evaluation
├── Bert_uncased_unclean_COLAB.ipynb      # multilingual BERT (uncased) – variant
├── Bert_Scielo_cased_unclean_COLAB.ipynb # Spanish biomedical BERT (SciELO)
├── RoBERTa_unclean_COLAB.ipynb           # RoBERTa-base
├── *.ipynb (non-COLAB)                   # local versions of the same experiments
├── nlp_utils.py        # data loading, offset-aware WordPiece tokenisation, sentence-split fragmenting,
│                       # MAP evaluation (adapted from the official CANTEMIST library), early-stopping callback
├── preparing_training.py  # PyTorch Dataset / DataLoader helpers
├── dataloaders/        # serialized train / dev / test DataLoaders
└── results/            # evaluation outputs per model (loss, micro + per-class ROC-AUC)
```

## Running it

Each notebook has an **Open in Colab** badge at the top.

1. Download CANTEMIST and upload it to your Google Drive under `MyDrive/TFM/dataset/`.
2. Open a notebook in Colab, select a GPU runtime and run all cells (the notebook mounts Drive).

Main dependencies: `torch`, `transformers`, `scikit-learn`, `pandas`, `numpy`, `trectools` (for MAP).

## Author

**Laura Valencia Gracia** — Data Scientist & AI Engineer (GenAI / NLP) ·
[Portfolio](https://kit57.github.io/) · [LinkedIn](https://www.linkedin.com/in/laura-valencia-gracia-160109120/) ·
[GitHub](https://github.com/kit57)
