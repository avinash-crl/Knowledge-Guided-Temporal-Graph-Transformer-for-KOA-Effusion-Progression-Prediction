# Graph Transformer for KOA Severity Analysis using Medical Images

This repository contains an X-ray-only research prototype for knee osteoarthritis (KOA) assessment. The user uploads one cropped AP/PA knee radiograph; no clinical CSV, patient selector, or MRI is required at inference.

## Current outputs

- Current Kellgren–Lawrence (KL) grade: 0–4
- Current radiographic OA severity
- Current clinical effusion-presence probability
- Future 24-month clinical effusion-presence probability
- 24-month clinical progression-risk proxy
- Estimated pain score and pain trajectory
- Image-plane femur–tibia alignment screening
- Suggested review pathway
- Downloadable JSON assessment report

> **Important:** KL grade is the primary radiographic severity target. The current checkpoint's 24-month score comes from a longitudinal clinical-effusion outcome and is shown as a **progression proxy**. It is not a directly trained future KL-grade probability. The app does not report or simulate fluid volume.

## Architecture

```text
Knee X-ray
   ↓
Automatic border crop, contrast standardization, resize to 224 × 224
   ↓
Frozen ImageNet-pretrained ResNet-18 encoder
   ↓
Four-region anatomical graph mixing
   ↓
Two-layer Transformer self-attention
   ↓
Five-fold ensemble of multi-task heads: KL grade, current/future effusion, pain
```

OAI clinical variables are used as supervision during training only. The clinical teacher uses age, BMI, WOMAC pain, WOMAC total, current clinical effusion, pain change, and WOMAC change. The deployed app receives only an X-ray.

The presentation architecture image is available at `assets/xray_koa_architecture.png`.

## Data and preprocessing

- OAI clinical visits: baseline, 24 months, and 48 months
- X-rays are matched by candidate patient ID and knee side
- Approximately stratified five-fold validation keeps each patient inside one fold
- Images are converted to grayscale, cropped, contrast-standardized, resized to 224 × 224, and ImageNet-normalized
- Training augmentation includes small rotation, horizontal reflection, brightness/contrast changes, and feature noise
- Class-weighted focal loss addresses the uncommon positive effusion targets
- Cosine learning-rate scheduling, early stopping, gradient clipping, and a five-model ensemble improve stability
- Fold-specific probability calibration and ensemble spread provide confidence information
- Missing clinical values are median-imputed using the training split and standardized using training statistics

The supplied image archive supports current KL classification because its folders provide KL labels 0–4. A genuine future KL-grade model requires verified baseline and follow-up radiographs for the same patient and knee. The current image visit provenance remains an important dataset limitation.

## Quick start

Use Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open the displayed local URL, upload one knee X-ray, and click **Run OA analysis**.

## Clinical-data preparation

The OAI `AllClinical*.xpt` files may be SAS CPORT archives rather than standards-compliant XPORT tables. CPORT files must be restored using SAS `PROC CIMPORT`; renaming their extension is not conversion.

The included preparation command detects the format. With a local SAS installation:

```powershell
python prepare_clinical_data.py "C:\Users\91780\Downloads\AllClinical_SAS" `
  --output-dir data\clinical_csv `
  --sas-executable "C:\Program Files\SASHome\SASFoundation\9.4\sas.exe" `
  --combine
```

Without local SAS, generate `data/clinical_csv/convert_cport.sas`, run it in SAS Studio, and place the resulting CSV files in `data/clinical_csv/raw`.

## Validation

```powershell
python -m unittest discover -s tests -v
```

Reported evaluation metrics describe this research dataset and checkpoint only. They do not establish clinical validity or generalization to other hospitals, acquisition protocols, or patient populations.

The current five-fold out-of-fold results are:

- Future-effusion AUROC: 0.642; average precision: 0.262
- Current-effusion AUROC: 0.641; average precision: 0.234
- KL-grade accuracy: 0.463
- Future-effusion operating point: sensitivity 0.558, specificity 0.645
- Current-effusion operating point: sensitivity 0.618, specificity 0.592

Operating thresholds were selected from grouped out-of-fold predictions to balance sensitivity and specificity. Raw accuracy is not emphasized because most records have a negative effusion target.

## Known limitations

- The application is not a diagnostic device.
- It does not measure synovial-fluid volume from X-rays.
- Pain is estimated from learned associations and is not a patient-reported measurement.
- The alignment value is an image-plane screening estimate, not a calibrated full-limb hip–knee–ankle angle.
- The 24-month progression value is a clinical proxy until verified longitudinal KL labels are available.

Do not use this software for diagnosis or treatment decisions.
