## Project summary

This notebook (CM4126 Computer Vision coursework) builds a four-class brain tumour MRI classifier – glioma, meningioma, pituitary, no tumour – on the Kaggle Brain Tumor MRI Dataset (Nickparvar, 7,200 images), and tests how far published-style results hold up once data leakage is removed. The reviewed paper is BiomedCoOp (Koleilat et al., CVPR 2025).

### What was done

| Stage | Notebook section | Summary |
|---|---|---|
| Paper review | 2.1 | 500-word critical review of BiomedCoOp, which uses the same dataset |
| Data exploration | 2.2–2.4 | Class balance, image sizes, colour modes, intensity and scan-view checks |
| Leakage check | 2.5 | MD5 (exact) + perceptual hash with pixel-correlation confirmation (near-duplicates): **435 of 1,600 test images (27%) have a copy in the Training folder**, including 81% of No Tumour test images |
| Clean splits | 2.6–2.8 | Leaked and duplicate training images removed (4,131 train / 689 validation, grouped by duplicate cluster); official test set left unchanged |
| Baseline | 3 | 4-block CNN trained from scratch (v1, then an improved v2) |
| Transfer learning | 4.1–4.2 | ResNet50 using the configuration published by Syed et al. (2024), and EfficientNetB0 |
| Leakage experiment | 4.1, 4.4 | Same ResNet50 trained on the original (leaky) and the cleaned data |
| Enhancement | 4.3 | Brain cropping + CLAHE tested on both backbones |
| Explainability | 4.5 | Grad-CAM heat-maps for correct and incorrect predictions |
| External validation | 4.6 | All models tested, without retraining, on the Epic & CSCR Hospital dataset (Hira et al., 2025) |
| Demo | 4.7 | Streamlit app with model selector, prediction and Grad-CAM |

### Key results (test accuracy, official 1,600-image test set)

| Model | Training data | Accuracy |
|---|---|---|
| Baseline CNN v1 | Clean | 0.774 |
| Baseline CNN v2 | Clean | 0.858 |
| EfficientNetB0 | Clean | 0.855 |
| EfficientNetB0 + crop/CLAHE | Clean | 0.851 |
| ResNet50 (Syed et al. configuration) | Clean | 0.921 |
| ResNet50 + crop/CLAHE | Clean | **0.931** |
| ResNet50 (Syed et al. configuration) | As provided (leaky) | 0.950 |

### Main findings

- **Leakage inflates accuracy.** The model trained on the original folders scores 0.986 on test images that have a copy in training, but 0.936 on unseen ones; the clean model scores about the same on both (0.929 / 0.918).
- **Transfer learning beats the baseline** (0.858 → 0.921), mainly by catching more gliomas and meningiomas. Crop + CLAHE gave no meaningful gain.
- **The "external" dataset largely overlaps the Kaggle data:** 9,106 of its 12,064 images (75%) are copies of Kaggle images. Only the 2,867 genuinely new images were used.
- **The internal ranking does not hold externally.** EfficientNetB0 generalised best (0.818, a 3.7-point drop, 79 missed tumours); the best internal model, ResNet50 + crop/CLAHE, dropped 22.4 points to 0.707 and missed 693 tumours. Most models fail by predicting No Tumour for unfamiliar tumour images.
- **Comparison with BiomedCoOp** (83.3 ± 1.34%, 16 images per class) is indicative only: it uses a different test split and far fewer labelled images.

**Limitations:** single training run per model, slice-level splits (no patient IDs), and qualitative Grad-CAM evidence. See Section 5 of the notebook.


## Environment

Models were trained on **WSL2 (Ubuntu 24.04) with an NVIDIA GPU**. The exported notebook loads the saved models (`RETRAIN = False`), so it also re-runs on **native Windows (CPU only)** – TensorFlow ≥ 2.11 does not support GPUs on native Windows.

| Component | Version |
|---|---|
| Python | 3.12.10 |
| TensorFlow / Keras | 2.21.0 / 3.15.1 |
| NumPy / pandas / OpenCV | 2.5.4 / 3.1.0 / 5.0.0 |

Full pinned versions are in the requirements files:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # Linux / WSL (includes nvidia-* CUDA packages)
pip install -r requirements-win.txt  # Windows: same file without the nvidia-* packages
```

## Data and models (not stored in Git)

These folders are excluded from the repository because of their size. Place them in the project root, next to the notebook.

| Folder | Contents | How to get it |
|---|---|---|
| `Data/` | Kaggle Brain Tumor MRI Dataset (Nickparvar), **version 2** – 7,200 images | Download from [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and unzip so the folder holds `Training/` and `Testing/` |
| `external_data/` | Epic & CSCR Hospital dataset (Hira et al., 2025), **Version 1** – 12,064 images | Download [Version 1 from Mendeley Data](https://data.mendeley.com/datasets/zwr4ntf94j/1) and copy its `Train` and `Test` folders to `external_data/cscr_train` and `external_data/cscr_test` |
| `models/` | Trained Keras models and training histories | **Not included** (≈ 1 GB in total). Created automatically when the notebook trains the models – see *Reproducing the results* |
| `Data_enhanced/` | Cached crop + CLAHE images | **Created automatically** on the first run (Section 4.3) |
| `figures/` | Saved plots | **Created automatically** when the notebook runs |

> **Dataset versions matter.** Both datasets have been updated since this work was done. The notebook asserts the expected image counts (7,200 Kaggle, 12,064 external) and stops with an error if a different version is used.

Expected layout:

```
├── Brain_Tumor_MRI_Classification_DC.ipynb
├── app.py                     # written by the notebook (Section 4.7)
├── requirements.txt / requirements-win.txt
├── Data/
│   ├── Training/{glioma,meningioma,notumor,pituitary}/
│   └── Testing/{glioma,meningioma,notumor,pituitary}/
├── external_data/
│   ├── cscr_train/{glioma,meningioma,notumor,pituitary}/
│   └── cscr_test/{glioma,meningioma,notumor,pituitary}/
└── models/
    ├── baseline_cnn.keras               + baseline_cnn_history.json
    ├── baseline_cnn_v2.keras            + baseline_cnn_v2_history.json
    ├── resnet50_paper.keras             + resnet50_paper_history.json
    ├── resnet50_paper_asprovided.keras  + resnet50_paper_asprovided_history.json
    ├── resnet50_paper_enhanced.keras    + resnet50_paper_enhanced_history.json
    ├── efficientnetb0_ft.keras          + efficientnetb0_ft_history.json
    └── efficientnetb0_ft_enhanced.keras + efficientnetb0_ft_enhanced_history.json
```

## Reproducing the results

The trained models are **not included** in this submission because of their size. All reported results, figures and tables are saved as outputs in the notebook, so they can be read without re-running it.

To reproduce them:

1. Set up the environment and the `Data/` and `external_data/` folders as above.
2. Open the notebook and choose **Restart Kernel and Run All**.
3. Each model is trained automatically because `models/` is empty (`train_or_load` trains any model whose file is missing, even with `RETRAIN = False`), then saved to `models/`. Later runs load these saved models and finish in a few minutes.

**Training time and hardware.** Training needs an NVIDIA GPU (WSL2 or Linux); CPU-only training is not practical. On the GPU used for this work, the baseline CNNs took 26 and 60 minutes and each ResNet50 model about 70 minutes, so a full first run takes roughly 6–7 hours.

**Expected variation.** Seeds are fixed and TensorFlow op determinism is enabled, but GPU training is not guaranteed to be bit-for-bit identical across hardware and driver versions, so retrained models may differ slightly from the reported numbers. The data preparation, duplicate detection and splits are deterministic and reproduce exactly.

## Streamlit demo

After the notebook has run (it writes `app.py` and `app_models.json`):

```bash
streamlit run app.py
```

Choose a model in the sidebar and upload an MRI slice to see the prediction, class probabilities and Grad-CAM heat-map. Models trained on enhanced images automatically get the same crop + CLAHE preprocessing.