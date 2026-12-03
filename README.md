# A Heterogeneous Ensemble Framework for Generalisable Deepfake Detection

Final year dissertation, UWE Bristol, 2026. The full write-up, including the literature review, methodology, ablation studies and references, is in the [project report](docs/report.pdf).

## Abstract

This project investigates whether a heterogeneous ensemble combining architecturally diverse models can improve generalisation compared to single-architecture approaches. Three models with distinct feature extraction paradigms were implemented: EfficientNetB0 (CNN), Swin Transformer (Vision Transformer), and CLIP with LN-tuning (Vision-Language Model). All models were trained on FaceForensics++ and evaluated on Celeb-DF v2 without fine-tuning. Two decision-level ensemble fusion strategies – simple weighted and class-weighted averaging – were evaluated at the frame level to determine whether class-specific complementarity is exploitable through probability-weighted combination. Given that most deepfake content is distributed as video, the framework was further extended with an LSTM temporal model (using feature-level fusion) to capture frame-to-frame inconsistencies that static image-based approaches cannot detect. A web application was also developed to test the practical feasibility of the proposed ensemble in real-world scenarios.

Evaluation shows that architectural diversity provides measurable generalisation benefits: the LSTM temporal ensemble achieved 80.99% AUC-ROC on Celeb-DF v2, exceeding the strongest published baseline (SPSL at 76.50%) by 4.49 percentage points. Further analysis, via ablation studies, confirms that each architecture contributes complementary information. Notably, CLIP achieved the highest cross-dataset AUC-ROC among individual models despite having the lowest in-domain accuracy, suggesting that vision-language representations may offer a promising but under-explored direction for generalisable deepfake detection.

## Motivation and hypothesis

While deep learning-based detection systems have achieved near-perfect accuracy on benchmark datasets, their performance often degrades significantly when evaluated on unseen data. The hypothesis is that by combining models with inherently different approaches to feature extraction – local convolutional features (CNN), global self-attention (ViT), and semantic vision-language representations (VLM) – the ensemble will identify complementary clues of manipulation that generalise more robustly to data shifts.

## Results

### Comparison with published methods

All models are trained on FaceForensics++ (c23) and evaluated on Celeb-DF v2.

| Method | Type | Year | FF++ c23 AUC-ROC | Celeb-DF v2 AUC-ROC | AUC-ROC loss |
|---|---|---|---|---|---|
| Xception | CNN | 2019 | 0.9637 | 0.7365 | -0.2272 |
| EfficientNet-B4 | CNN | 2019 | 0.9567 | 0.7487 | -0.2080 |
| F3Net | Frequency | 2020 | 0.9635 | 0.7352 | -0.2283 |
| RECCE | Spatial | 2022 | 0.9621 | 0.7319 | -0.2302 |
| SPSL | Frequency | 2021 | 0.9610 | 0.7650 | -0.1960 |
| UCF | Spatial | 2023 | 0.9705 | 0.7527 | -0.2178 |
| **LSTM Ensemble (this project)** | **Temporal Ensemble** | **2026** | **0.9934** | **0.8099** | **-0.1835** |

All baselines are drawn from [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench) (Yan et al., 2023), a standardised benchmark that trains all methods on FaceForensics++ c23 under unified preprocessing, providing a controlled basis for comparison. None of the baselines use temporal modelling or ensemble fusion; the comparison therefore reflects the impact of these design choices rather than a strictly like-for-like architectural evaluation.

### Individual models and ensembles

Frame-level results for the three models and the two fusion strategies, with the video-level LSTM ensemble in the last row:

| Model | Level | Accuracy | AUC-ROC | F1 | Real recall | Fake recall |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | Frame | 71.23% | 0.7625 | 81.68% | 20.84% | 97.17% |
| Swin Transformer | Frame | 69.69% | 0.7030 | 79.76% | 29.34% | 90.46% |
| CLIP (LN-tuning) | Frame | 67.72% | 0.7846 | 71.22% | 81.71% | 60.51% |
| Simple weighted ensemble | Frame | 72.17% | 0.7875 | 81.44% | 32.62% | 92.52% |
| Class-weighted ensemble | Frame | 72.20% | 0.7881 | 81.46% | 32.82% | 92.47% |
| **LSTM ensemble** | **Video** | **74.17%** | **0.8099** | **82.10%** | **44.00%** | **89.71%** |

### Key points

- **Real-class recall.** The LSTM ensemble raises real-class recall from 32.82% (class-weighted frame-level ensemble) to 44.00%, a gain of 11.18 percentage points. Real recall is the primary failure mode of the frame-level models under domain shift. Fake recall falls slightly, by 2.76 points.
- **CLIP.** CLIP has the highest cross-dataset AUC-ROC of the individual models (0.7846) despite having the lowest in-domain accuracy, and its class recall is more balanced than that of the CNN and Transformer models (81.71% real, 60.51% fake).
- **Ensembles.** Both ensembles outperform all individual models in both accuracy and AUC-ROC, with the class-weighted marginally exceeding the simple-weighted variant (0.7881 vs 0.7875 AUC-ROC).

### Limitations and further work

- Cross-dataset performance, while stronger than published baselines, still drops substantially (96.13% -> 74.17% accuracy), reflecting the persistent difficulty of generalising across synthesis methods and compression pipelines. The ensemble's computational footprint (~460M parameters) could also present challenges for real-time deployment.
- The frame-level and temporal models also differ in fusion strategy (decision-level vs feature-level), and the observed improvement may partially reflect the benefit of richer feature-level integration in addition to temporal modelling.
- Decision-level fusion produced near-identical results because the models' validation AUC-ROC scores were nearly equal, leaving little room for class-specific weighting. Under domain shift, real recall is 32.82% for the best frame-level ensemble and 44.00% for the LSTM ensemble, against 81.71% for CLIP alone, so more sophisticated fusion, such as learned weighting or meta-classifiers, may better exploit CLIP's real-class strength. This was not tested here.

## Repository structure

```
data/           02_deepfake_detection_download.ipynb
preprocessing/  03_deepfake_detection_preprocessing.ipynb
training/       05_efficientnet_b0_full_training.ipynb
                06_swin_transformer_full_training.ipynb
                07_clip_ln_tuning_full_training.ipynb
ensemble/       08_ensemble_fusion.ipynb
                09_ablation_study.ipynb
temporal/       11_lstm_temporal_modelling.ipynb
evaluation/     10_celeb_df_cross_dataset_evaluation.ipynb
                12_lstm_celeb_df_evaluation.ipynb
web_demo/       deepfake_demo_viva.ipynb
docs/           report.pdf
```

The numbering follows the original project, so there is no notebook 01 or 04. The notebooks keep their saved outputs, so you can read the training curves and results here without re-running anything. Notebook 07 (CLIP with LN-tuning) follows the method of [Yermakov et al. (2025)](https://arxiv.org/abs/2503.19683). The web demo is a Flask app that takes an uploaded image or video and returns a real/fake verdict, a confidence score, each model's probability and Grad-CAM heatmaps.

## Running the notebooks

The notebooks were written for Google Colab (Pro+, A100 High-RAM runtime) with data and results stored on Google Drive. Each one installs its own dependencies in its first cells.

This is not a one-click reproduction. You need access to both datasets, a GPU, and several hours of training. The trained checkpoints are not included because of their size.

### 1. Get the datasets

Neither dataset is included here, and both have their own terms of use.

- **FaceForensics++:** notebook 02 downloads it with the official download script. Access is by request and you must accept the dataset terms. This project uses the c23 compression level.
- **Celeb-DF v2:** request it from the dataset authors.
- **FaceForensics++ splits:** download the official `train.json`, `val.json` and `test.json` from the [FaceForensics repository](https://github.com/ondyari/FaceForensics) (`dataset/splits`). No notebook here saves them, but the training notebooks read them.

### 2. Create this folder in your Google Drive

The notebooks expect everything under `MyDrive/Deepfake_Detection_Project/`:

```
Deepfake_Detection_Project/
├── data/
│   ├── faceforensics++/
│   │   ├── raw/          videos from notebook 02
│   │   ├── processed/    face crops from notebook 03
│   │   │                 (original, Deepfakes, Face2Face, FaceSwap, NeuralTextures)
│   │   └── splits/       train.json, val.json, test.json
│   └── celeb-df-v2/
│       ├── Celeb-real/, Celeb-synthesis/, YouTube-real/
│       ├── List_of_testing_videos.txt
│       └── processed/    face crops from notebook 10
├── checkpoints/          efficientnet_b0, swin_tiny_patch4_window7_224,
│                         clip_ln_tuning, lstm_temporal
├── results/              written by the training, ensemble and evaluation notebooks
└── features/
    └── lstm_temporal/    feature cache from notebook 11
```

To use a different location, replace `/content/drive/MyDrive/Deepfake_Detection_Project` with your own path in each notebook (find and replace works).

### 3. Run in this order

| Step | Notebook | Needs | Produces |
|---|---|---|---|
| 1 | `02` download | FaceForensics++ access | raw videos |
| 2 | `03` preprocessing | raw videos | 224×224 face crops (MTCNN) |
| 3 | `05`, `06`, `07` training | face crops, splits | checkpoints for the three models |
| 4 | `08` ensemble fusion | the three checkpoints | `ensemble_weights.json`, `test_predictions.npz` |
| 5 | `09` ablation study | `test_predictions.npz` | ablation tables and figures |
| 6 | `11` LSTM temporal model | the three checkpoints | LSTM checkpoint, feature cache |
| 7 | `10` Celeb-DF evaluation | the three checkpoints, Celeb-DF v2 | Celeb-DF face crops, frame-level results |
| 8 | `12` LSTM Celeb-DF evaluation | LSTM checkpoint, output of step 7 | video-level results |
| 9 | `web_demo` | all four checkpoints, `ensemble_weights.json` | Flask app with a temporary public URL (Cloudflare tunnel) |
