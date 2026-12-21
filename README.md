# Sentence Similarity and Generated Text Detection

Two team projects explore how to compare sentences and how to identify generated text. The first treats meaning as a similarity problem, while the second tests whether text features can distinguish human and model outputs.

[Inspect the distance analysis](final-pj/1.Data-Processing.ipynb) · [Project index](https://github.com/lllllllllLLLLLR/lllllllllLLLLLR#projects-by-research-area) · Jan – Feb 2026 source files · GitHub, Oct 2026

![Cosine distance → Text pair → Vector encoding → Cosine distance → Check outliers](docs/figures/method.svg)

## What to check

Two proportional vectors can have zero cosine distance despite different magnitudes. The cleaning step records invalid distances separately. A distance alone cannot establish authorship.

Start with the numeric conversion in the linked notebook. Check invalid values before estimating a distribution.

## Checking cosine distances

The last analysis cell in [data processing](final-pj/1.Data-Processing.ipynb) converts numeric strings, counts invalid values and includes both endpoints of the cosine distance range. Missing and out-of-range entries remain unclassified. Near-identical vectors alone cannot establish who wrote a passage.

## What’s inside

- **Core labs** (`lab/`): tokenization / word-embedding prep, text
  classification pipeline, and a todo notebook covering n-grams, TF-IDF and
  simple baselines.
- **Assignment 3** (`assignment3/`): supervised text-classification practical.
- **Final project 1 — domain-style / cosine-similarity analysis**
  (`final-pj/`): data processing, vectorization with sentence-transformers,
  and a MAGE / Longformer training scaffold (upstream code vendored under
  `final-pj/mage/`). Compiled report: `final-pj/NLP_Project_Report.pdf`.
- **Final project 2 — AI-generated-text detection** (`ai-detection/`): linear
  baselines (LogisticRegression, LinearSVC, CalibratedClassifierCV) trained
  on CMV human vs. machine-continuation corpus. Report:
  `ai-detection/NLP_Project_Report AI Detection.pdf`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords')"
jupyter lab
```

## Layout

```
lab/                # 1-Lab course notebooks (1, 2, 4, 5)
assignment3/        # Assignment 3 notebook
final-pj/
├── 1.29.ipynb                  # main final-project notebook
├── 1.Data-Processing.ipynb
├── NLP_Project_Report.pdf
├── NLP_Presentation.pdf
├── figures/                    # result figures
└── mage/                       # vendored MAGE / Longformer scaffold
ai-detection/
├── 1.Data-Processing.ipynb
├── NLP_Project_AI_Detection.ipynb
├── visualization.ipynb
└── NLP_Project_Report AI Detection.pdf
```

## Notes

- Large datasets (`enwiki-50k_100d.txt`, `cleaned_dataset.csv`,
  `cleared_data.csv`, `final_dataset_v1.zip`, `texts/`) are excluded; the
  notebooks reference them locally but they are not redistributed here.
- `final-pj/mage/` is a vendored copy of the upstream MAGE Longformer training
  scaffold (kept under its own LICENSE), used as starting code for the final
  project.
