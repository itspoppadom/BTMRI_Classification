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