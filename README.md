# DentalDiagnosisAI — Orthodontic Cephalometric Analysis

🦷 AI-assisted cephalometric analysis for orthodontists. Upload a lateral cephalometric X-ray and the app:

1. **Places 19 cephalometric landmarks** automatically (two-stage deep learning model).
2. **Computes standard measurements**: SNA, SNB, ANB, FMA, SN-MP, gonial angle, facial height index (S-Go/N-Me), overjet, overbite, lip position to the Sn-Pog' line, and anterior face height.
3. **Classifies the patient**: skeletal Class I / II / III and vertical pattern (hypo-, normo- or hyperdivergent).
4. **Lists considerations for the orthodontist**, adjusted for growth status (growing vs adult).
5. **Flags landmarks the model is unsure of** (shown in red) so the clinician can check them, and exports a JSON report.

**🌐 Use it online:** https://aalezz.github.io/DentalDiagnosisAI/. Upload a ceph and get the diagnosis and treatment considerations in your browser. The AI runs on your own device; the X-ray is never uploaded. The web app's source is in [`docs/`](docs/).

![Example analysis](docs/example.jpg)

> ⚠️ **Clinical decision support only.** This tool does not replace an orthodontist. Every landmark,
> measurement and suggestion must be reviewed and confirmed by a qualified clinician before diagnosis or treatment.

## Run it

```bash
pip install -r requirements.txt
python app.py
```

Open http://localhost:7860, upload a lateral ceph (JPG, PNG or DICOM, patient facing right), then click **Analyse**.

- **Pixel size:** millimetre values (overjet, overbite, lip distances) need the X-ray's pixel size. DICOM files provide it automatically; for JPG/PNG enter it in the form (default 0.1 mm/pixel). Angles and ratios don't depend on it.
- Runs on a normal CPU in a few seconds per image; no GPU needed.

## How it works

| Stage | Model | What it does |
|---|---|---|
| 1. Coarse localisation | ResNet34 U-Net (heatmap regression), 448×352 input | Finds all 19 landmarks on the whole image |
| 2. Refinement | ResNet34 U-Net on 96×96 patches at 2× higher resolution | Re-centres each landmark precisely |
| 3. Analysis | Geometry (`dentaldx/ortho.py`) | Measurements, norms, classification, considerations |

**Landmarks:** Sella, Nasion, Orbitale, Porion, Point A, Point B, Pogonion, Menton, Gnathion, Gonion, lower incisor tip, upper incisor tip, upper lip, lower lip, subnasale, soft tissue pogonion, PNS, ANS, Articulare.

**Norms used:** Steiner (SNA 82±2°, SNB 80±2°, ANB 2±2°), Tweed (FMA 25±5°), Jarabak (gonial angle, FHI) and Burstone (lips to Sn-Pog'). These are adult Caucasian norms; adjust `NORMS` in `dentaldx/ortho.py` for your population (Arab and Asian populations often show more protrusive lips and different angular norms).

## Accuracy

Trained on 270 cephalograms and tested on **100 cephalograms the model never saw** (ISBI 2015 Test2 set). Full numbers are in [`docs/ceph_metrics.json`](docs/ceph_metrics.json).

| Metric | Result |
|---|---|
| Mean landmark error, all 19 landmarks | 2.26 mm |
| Mean landmark error, 16 landmarks (excluding Point B, soft tissue pogonion and Orbitale, see below) | ~1.5 mm |
| Landmarks within 2 mm / 3 mm / 4 mm | 62.5% / 74.6% / 82.7% |
| Mean error: ANB / SNA / SNB | 1.1° / 1.6° / 1.4° |
| Mean error: FMA / SN-MP | 2.4° / 1.7° |
| Mean error: overjet / overbite | 0.7 mm / 1.0 mm |
| Skeletal class agreement with the expert | 77% |
| Vertical pattern agreement with the expert | 85% |

Most landmarks (Sella, Nasion, Menton, Pogonion, Gnathion, incisor tips) are within about 1 mm. **Point B, soft tissue pogonion and Orbitale** show a consistent offset on the test set, because the annotators of that set placed those points differently from the training set. Check these three points carefully, and treat the lip measurements (which depend on soft tissue pogonion) and ANB/SNB (which depend on Point B) with that in mind. Most disagreements in skeletal class are borderline cases near the 0° and 4° ANB cut-offs.

## Retrain

The training data is the public **ISBI 2015 Grand Challenge cephalometric dataset** (400 images, 0.1 mm/pixel, 19 landmarks): Wang C-W *et al.*, "A benchmark for comparison of dental radiography analysis algorithms", *Medical Image Analysis* 31 (2016). Download it, then:

```bash
export CEPH_DATA=/path/to/isbi2015        # contains cepha400/cepha400/*.jpg and *_senior.csv
mkdir -p pretrained && curl -L -o pretrained/resnet34-43635321.pth \
  https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/resnet34-43635321.pth
python training/train_ceph.py 40      # stage 1 -> outputs/ceph_best.pt
python training/train_refine.py 15    # stage 2 -> outputs/refine_best.pt
python training/eval_ceph.py          # test-set metrics
```

To improve accuracy for your clinic, add your own annotated cephalograms (more images, local population) and retrain. A GPU makes this much faster.

## Project layout

```
app.py                  Web app (Gradio)
dentaldx/landmarks.py   Landmark models and inference
dentaldx/ortho.py       Measurements, norms, classification, considerations
weights/                Trained model weights
training/               Training and evaluation scripts
docs/                   Example output and test metrics
```

## Licence

Code: MIT (see `LICENSE`). Trained weights are derived from the ISBI 2015 dataset; check its terms before any commercial use.
