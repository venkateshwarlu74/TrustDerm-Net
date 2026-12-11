# TrustDerm-Net Desktop Demo

A Windows desktop app that runs the trained TrustDerm-Net student (the 5.6 M-parameter MobileViT-S model from the paper) on a single dermoscopic image.

> **Research prototype, not a medical device.** It must not be used to diagnose patients. The model was trained on dermoscopic images (HAM10000). On ordinary smartphone photos (PAD-UFES-20) its melanoma AUROC was 0.43, so do not present it as a phone-camera screener. On external dermoscopic images (ISIC 2020, 33,126 images) melanoma AUROC was 0.76 and triage AUROC 0.75.

## How to start

- **Double-click** `app\Run_TrustDerm_GUI.bat`, or
- from the repository folder run: `python app\trustderm_gui.py`
- **For a demo**, which opens an image and analyses it straight away:
  `python app\trustderm_gui.py --open path\to\image.jpg`
- **Without a window** (prints a text report):
  `python app\trustderm_gui.py --cli IMAGE --age 60 --sex male --site torso --model ens`

Loading the five models takes a few seconds. On a laptop processor (Intel Core i5-8265U, no graphics card) a full analysis, with Grad-CAM for all five fold models, takes about 4 s; a single fold model takes under 1 s.

## What you do

1. Click **Open dermoscopic image…** and choose a JPG, PNG or **DICOM** file. For DICOM, age, sex and lesion site are filled in from the header (PatientAge, PatientSex, AnatomicRegionSequence or BodyPartExamined); check and correct them if needed.
2. Optionally enter **age, sex and lesion site**. Leave them blank or "Unknown" if they aren't known; the model uses its learned "missing" tokens, as in the paper.
3. Choose the **model**: the ensemble of the 5 fold students (the default), or a single fold.
4. Click **Analyse**. **Save report…** writes four files: a text report, the Grad-CAM image, an **HL7 FHIR R4** bundle (`.fhir.json`: DiagnosticReport with status "preliminary", Observations for triage, referral, class and concept probabilities, and a Device resource) and a **DICOM Secondary Capture** (`.dcm`) that joins the source study when the input was DICOM. Codes are local, not SNOMED CT or LOINC. On the command line add `--fhir OUT.json --dicom OUT.dcm`.

## What the app shows

| Panel | Meaning | Method in the paper |
|---|---|---|
| Model input | The image after hair removal, Shades-of-Gray colour correction and centre crop, exactly as in training | Preprocessing |
| Triage: screen-positive / screen-negative | Stage-1 P(malignant) compared with the threshold t_mal, which was set on validation for 95% sensitivity. On the HAM10000 test set it caught 95.5% of malignant lesions but also flagged about 40% of benign ones (specificity 59.8%). So "screen-positive" means "needs review", not "cancer". | Decision rules (triage threshold) |
| Model is confident / Refer to a dermatologist | Evidential uncertainty u = K/S compared with τ_u, the threshold that keeps 80% of validation cases (κ = 0.8) | Hierarchical evidential classification; decision rules (referral) |
| Diagnosis probabilities | 7-class composite probabilities; red bars are malignant classes | Hierarchical evidential classification |
| Seven-point checklist concepts | Concept-head probabilities; values ≥ 0.5 (dashed line) are shown in bold as "present" | Concept head |
| Grad-CAM | The regions that raised the predicted class, averaged over the selected models | Concepts and explanations |

The thresholds come from `results\student_eval_v2\results\student_fold{0..4}.json`. For the ensemble, the app averages the five folds' probabilities, uncertainties and thresholds. That is a convenience for the demo and is not the protocol used in the paper, where each fold is evaluated separately.

## Checks done (2026-10-15; rechecked 2026-11-16)

- **Same predictions as the paper.** On 109 HAM10000 test images, the app (fold 0) agrees with the saved fold-0 predictions on the predicted class for 109/109 images. The largest probability difference is 0.013, which comes from JPEG re-encoding in the training cache.
- **GUI.** It was opened and tested on a melanoma test image (ISIC_0027263): screen-positive, confident, melanoma 89% (five-fold ensemble).
- **Same weights as the published record (2026-11-16).** The five checkpoints are identical to those in the Zenodo deposit (doi:10.5281/zenodo.24216402). 

## Benign / malignant only version

`trustderm_binary_gui.py` (launcher `Run_TrustDerm_Binary_GUI.bat`) is a simpler screen for users who only need the benign/malignant decision. It uses the same five fold models, thresholds and preprocessing as the full app, and shows:

- the result: **Likely benign** (screen-negative) or **Possibly malignant: needs review** (screen-positive), from P(malignant) ≥ t_mal;
- P(malignant) on a bar with the threshold marked (square-root scale, so the low threshold of about 0.015 stays visible);
- the referral flag from the uncertainty u, exactly as in the full app;
- a Grad-CAM map of the benign/malignant decision: the gradient of log P(malignant) for a screen-positive result, or of log P(benign) for a screen-negative one. The full app's map explains the 7-class prediction instead.

"Malignant" means melanoma, basal cell carcinoma or actinic keratosis / SCC, as in the paper. Command line: `python app\trustderm_binary_gui.py --cli IMAGE --age 60 --sex male --site torso --model ens`.

Check (2026-11-16): on all 22 demo images it gives the triage and referral results listed in `demo_images\demo_cases.csv`, with P(malignant) and u identical to the full app.

## Files

- `trustderm_gui.py`: the app. It uses `code\model.py`, `code\preprocess.py` and `code\data.py` unchanged.
- `interop.py`: DICOM input and output (needs `pydicom`) and the HL7 FHIR report (standard library only).
- `Run_TrustDerm_GUI.bat`: double-click launcher.
- `trustderm_binary_gui.py` + `Run_TrustDerm_Binary_GUI.bat`: the benign/malignant-only app (see above).
- It needs Python 3.11 or later with Tkinter, torch, torchvision, timm, OpenCV, Pillow, NumPy and pandas, plus `pydicom` for DICOM (see `requirements.txt`).
- The model weights go in `results\student_v1\ckpt\student_fold{0..4}.pt` (about 21 MB each) and the thresholds in `results\student_eval_v2\results\student_fold{0..4}.json`. Both come from the `weights` folder of the Zenodo deposit (https://doi.org/10.5281/zenodo.24216402): copy `student_foldK.pt` unchanged and rename `student_foldK_thresholds.json` to `student_foldK.json`.

## Possible extensions (not part of the paper)

- **Android app.** Export the student to ONNX, quantize it, and run it with ONNX Runtime Mobile. This would need the `onnx` and `onnxruntime` packages.
- **Browser version.** A Gradio interface on Hugging Face Spaces. This would need `gradio`.
