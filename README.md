# BanglaAi: Cross-Generator Generalization in Bengali AI-Paraphrase Detection

Code, data, and figures for the manuscript *"Cross-Generator Generalization in Bengali AI-Paraphrase Detection: A Lightweight, Leakage-Aware Evaluation Framework"* (submitted to Machine Learning with Applications, Elsevier).

## Overview

This project measures whether Bengali AI-paraphrase detectors trained on one paraphrase generator (Qwen2.5-3B-Instruct) generalize to text paraphrased by unseen generators (NLLB-200 back-translation via English and Hindi pivots), using a leakage-free train/test protocol. Both a fine-tuned BanglaBERT-base transformer and three lightweight CPU-only classifiers (logistic regression, linear SVM, XGBoost) are evaluated, along with calibration, decision-threshold, and SHAP explainability analysis.

## Repository structure

```
BanglaAi/
├── notebooks/
│   └── Bangla_AI_Paraphrase_Detection_v5.ipynb   # full, self-contained pipeline (Colab-ready)
├── data/
│   ├── human_sentences.csv                        # 600 human-written Bengali sentences (Bangla Wikipedia)
│   ├── paraphrases_qwen.csv                        # training-generator paraphrases
│   ├── paraphrases_nllb_backtranslate.csv          # cross-generator paraphrases (EN pivot)
│   └── paraphrases_nllb_hindi_backtranslate.csv    # cross-generator paraphrases (HI pivot)
├── results/
│   ├── results_transformer.csv
│   ├── results_lightweight.csv
│   ├── results_all.csv
│   ├── results_threshold_analysis.csv
│   ├── results_multiseed_lightweight.csv
│   ├── results_multiseed_lightweight_summary.csv
│   ├── results_multiseed_significance.csv
│   └── results_multiseed_transformer.csv
├── figures/
│   ├── fig_generalization_gap.png                  # Fig. 1
│   ├── fig_multiseed_gap.png                       # Fig. 2
│   ├── calibration_curve.png                        # Fig. 3
│   └── shap_summary.png                             # Fig. 4
├── requirements.txt
└── README.md
```

## Reproducing the results

1. Open `notebooks/Bangla_AI_Paraphrase_Detection_v5.ipynb` in Google Colab (a free-tier T4 GPU is sufficient).
2. Run all cells top to bottom. The notebook is resumable: if `data/human_sentences.csv` and the `paraphrases_*.csv` files are already present, it skips regeneration and loads them directly.
3. Results are written to the `results/` CSVs and figures to `figures/`.

## Data

- **Human sentences**: 600 sentences sampled from `wikimedia/wikipedia` (Bengali, snapshot `20231101.bn`), filtered to 15–80 words.
- **Paraphrases**: generated with Qwen2.5-3B-Instruct (direct instruction-tuned rewrite) and NLLB-200-distilled-600M (back-translation via English and Hindi pivots).
- All data is synthetically generated for research purposes; no personally identifiable information is included.

## Citation

If you use this code or data, please cite the associated manuscript (citation details to be added upon acceptance/DOI assignment).

## License

MIT License (or replace with your preferred license before publishing).
