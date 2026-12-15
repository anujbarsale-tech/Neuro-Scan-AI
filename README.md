# NeuroScan AI

Explainable AI for Brain Tumor Classification using Cross-Gated Multi-Path Attention Fusion and Gate Consistency Loss.
EDI Project · Group 9, Division A · VIT Pune.

> **Educational research prototype. Not a clinically validated diagnostic system.**

## What works today vs. what is a placeholder

| Feature | Status |
|---|---|
| Website (Home, MRI Analysis, About, Team), responsive design | ✅ Working |
| Upload, preview, validation (browser **and** server), loading indicator | ✅ Working |
| Preprocessing (Pillow + OpenCV + NumPy) | ✅ Working |
| Honest "model not connected" state (no fake predictions) | ✅ Working |
| Automated tests (26) for pages, validation, preprocessing, heatmap helpers | ✅ Passing |
| Model loading, prediction, Grad-CAM code | 🟡 Written, **not run end-to-end** (PyTorch was unavailable when this was built). Needs your first test with a model. |
| `model/architecture.py` (Cross-Gated Fusion) | 🟡 **Example skeleton**, untrained. Replace with your real design. |
| Gate consistency loss | 🟡 **Example formula** – replace with yours. |
| Trained weights `neuroscan_model.pth` | ✅ **You must provide** |
| Dataset preparer (`training/prepare_dataset.py`), metrics, tests | ✅ Working, tested |
| Training pipeline (`training/train.py`) + Colab notebook | 🟡 Written, **not yet run** (no PyTorch or dataset was available when built) |
| Model performance section (About page) | ✅ Working; shows "no results yet" until `metrics.json` exists |
| Samples gallery (Tumor / No tumor tabs, enlarge, "Analyze this image") | ✅ Working. **Empty until you add real images** |
| Team roles, photos | ✏️ Placeholders – edit `content.py` |

Until the weights file exists, the site shows the uploaded image and a clear message, and **no prediction, confidence or heatmap**.

## 1. Run the website (VS Code terminal)

Install Python 3.10+ first. Open the `neuroscan_ai` folder in VS Code (File > Open Folder), then Terminal > New Terminal:

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. If PyTorch is slow to install, first run
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`, then the line above.

Run the tests: `python -m unittest discover -s tests -v`

## Adding sample images (Samples page)

The site does not ship MRI images: you must use real ones from your own dataset (and respect its licence).

**Easy way** (copies a random selection, shrinks to 512 px, saves clean PNGs and removes hidden metadata):
```bash
python tools/add_samples.py --tumor-dir "D:\\dataset\\test\\tumor" --no-tumor-dir "D:\\dataset\\test\\no_tumor" --per-class 12
```
**Manual way:** copy PNG/JPG files into `static/img/samples/tumor/` and `static/img/samples/no_tumor/`.

Then refresh http://127.0.0.1:5000/samples. Also:
1. Edit `SAMPLES_CREDIT` in `content.py` with your dataset name and licence.
2. Use images from your **test** split (never seen in training) if you demo predictions on them.
3. The label on each card comes from the folder it is in, not from the AI model.

## 2. Project structure (what each file does)

```
neuroscan_ai/
├── app.py              Flask server: pages + /api/status + /api/analyze
├── config.py           All settings (image size, class names, weights path, Grad-CAM layer)
├── content.py          Text for About + Team pages (edit names/roles here)
├── requirements.txt
├── templates/          HTML pages (base.html = shared navbar/footer)
├── static/css/style.css   All styling (colours are variables at the top)
├── static/js/main.js      Menu, animations, model-status badge
├── static/js/analyze.js   Upload, preview, calling the server, drawing results
├── utils/validation.py    Is the upload safe? (type, size, real image, dimensions)
├── utils/preprocessing.py Image -> numbers for the model
├── model/architecture.py  YOUR model goes here (skeleton provided)
├── model/loader.py        Loads weights, reports status honestly
├── model/predictor.py     Softmax prediction + confidence
├── model/gradcam.py       Grad-CAM + heatmap colouring + text explanation
├── model/weights/         Put neuroscan_model.pth here
├── static/img/samples/    tumor/ and no_tumor/ example images for the Samples page
├── tools/add_samples.py   Copies sample images from your dataset into the gallery
├── utils/samples.py       Lists the sample images
├── training/prepare_dataset.py  Builds train/val/test folders from a downloaded dataset
├── training/train.py        Trains 4 models (ablation), evaluates, exports weights + metrics.json
├── training/metrics.py      Accuracy, precision, recall, F1, confusion matrix
├── training/NeuroScan_Colab.ipynb  One-click Colab notebook
└── tests/test_app.py
```

**Request flow:** browser uploads image → `validate_upload` → preprocess → `get_model_state` → (if ready) `predict` → `GradCAM` → JSON → `analyze.js` draws the dashboard. Images are returned as base64 and never saved on the server.

## 3. Connecting your model (Stage 4)

You need to give us / provide:
1. **A trained weights file** saved with `torch.save(model.state_dict(), "neuroscan_model.pth")` → put in `model/weights/`.
2. **Your real architecture** in `model/architecture.py`: `build_model()` must return the same structure you trained.
3. Check `config.py` matches training: `IMAGE_SIZE`, `NORMALIZE_MEAN/STD`, `CLASS_NAMES` order (0 = absent, 1 = present).

Restart `python app.py`. The terminal prints the model status; the Home page badge turns green. Messages you may see: `pytorch_missing`, `weights_missing`, `architecture_error`, `weights_mismatch`.

**Quick model check** (do this before the website): in a Python shell
```python
from model.architecture import build_model; import torch
m = build_model().eval(); print(m(torch.randn(1,3,224,224)).shape)   # expect torch.Size([1, 2])
for n,_ in m.named_modules(): print(n)    # find your Grad-CAM layer name
```

## 4. Grad-CAM (Stage 5)

Set `GRADCAM_TARGET_LAYER` in `config.py` to the last layer producing `(B, C, H, W)` feature maps (default `"fusion"` matches the skeleton). `GradCAM` hooks that layer, back-propagates the predicted class score, weights the feature maps by their average gradient, applies ReLU and resizes to the image. The "What the model focused on" text is computed from the heatmap itself (location, area, number of blobs). Grad-CAM shows where the model looked, **not** a verified tumor location. If Grad-CAM fails, the prediction still shows with an explicit message.

## 5. Training (Stages 3 to 5 made easy)

You need **one thing from the team: a brain MRI dataset** (for example the "Brain Tumor MRI Dataset" on Kaggle; check its licence). Everything else is automated.

1. Zip the extracted dataset as `dataset.zip`. Make a Google Drive folder `NeuroScan` containing `dataset.zip` and `neuroscan_ai.zip` (this project).
2. Open `training/NeuroScan_Colab.ipynb` in Google Colab (Upload it at colab.research.google.com), choose **Runtime > Change runtime type > T4 GPU**, and run the cells top to bottom.
3. It prepares the data (`training/prepare_dataset.py`), trains 4 models for the ablation study (`training/train.py`), prints the real test results, and downloads `NeuroScan_trained.zip`.
4. Unzip it and copy **`neuroscan_model.pth` and `metrics.json`** into `model/weights/`. Restart the site: the badge turns green, predictions and Grad-CAM work, and the About page shows your measured accuracy, precision, recall, F1, confusion matrix and ablation table.

Running on your own laptop instead: `python training/prepare_dataset.py --source "<dataset folder>" --out data --use-existing-test` then `python training/train.py --data data --all` (slow without a GPU).

What is automated: duplicate removal, class merging, split, class-balanced training, augmentation, best-epoch selection on validation data, a single final test evaluation, and export.
What stays your job: the final design of the model and its gate consistency loss (the one in `model/architecture.py` is an example), judging whether the results are good enough, and explaining the limitations (no patient IDs, one dataset, no clinical validation).

## 6. Suggested 3-month plan

- Weeks 1–3: dataset + preprocessing, run this website, baseline ResNet.
- Weeks 4–7: two-path model, cross-gating, then gate consistency loss. Compare against the baseline (ablation).
- Weeks 8–9: Grad-CAM check, connect model, evaluate on test set.
- Weeks 10–12: error analysis, final report, viva rehearsal.

## 7. Viva notes

- The final site is Flask-based; the mid-sem deck listed Streamlit as "planned". Mention you moved to Flask.
- Mid-sem objectives say "selected tumour categories"; this site is binary (present/absent). Make sure everyone states the same scope.
- Be ready to explain: what a gate is (sigmoid 0–1 multiplier), why consistency loss, what Grad-CAM can and cannot prove, why confidence ≠ correctness, dataset limitations.
- Citing papers 5 and 8 (arXiv): say they are preprints.

## Deploying for the demo

Run locally with `debug=False` in `app.py` for the presentation. Do not expose it publicly or upload real patient data.
