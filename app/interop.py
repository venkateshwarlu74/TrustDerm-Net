"""Standards-based input and output for the TrustDerm-Net desktop application.

Input:  DICOM images (for example VL Photographic or dermoscopy objects) are read with pydicom. Patient age, sex and
        lesion site are taken from the DICOM header when present, so they need not be typed in.
Output: (1) a DICOM Secondary Capture image of the result (model input, Grad-CAM map and a text summary burnt in),
            placed in the same study as the source image when the source was DICOM, so a viewer or PACS files it
            with the patient's images;
        (2) an HL7 FHIR R4 Bundle with a DiagnosticReport, four Observations (triage, referral, seven-class
            probabilities, seven-point concepts) and a Device resource, as JSON.

Research prototype only; not a medical device. Codes are local (system URN below), not SNOMED CT or LOINC.
pydicom is needed only for DICOM; FHIR output uses the standard library.
"""
import base64, datetime as dt, io, json, re, uuid
from pathlib import Path

import numpy as np

SITES = ["head/neck", "upper extremity", "lower extremity", "torso", "palms/soles", "oral/genital"]
CODE_SYS = "urn:trustderm-net:codes"
APP_NAME = "TrustDerm-Net desktop application"
APP_VERSION = "1.1"
SC_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.7"      # Secondary Capture Image Storage

# DICOM BodyPartExamined / anatomic-region text -> the six sites used in training
_SITE_WORDS = [
    (4, ("PALM", "SOLE", "ACRAL")),
    (5, ("ORAL", "MOUTH", "LIP", "GENITAL", "PENIS", "VULVA", "SCROTUM")),
    (0, ("HEAD", "NECK", "FACE", "SCALP", "EAR", "NOSE", "CHEEK", "FOREHEAD")),
    (1, ("UPPER EXTREMITY", "UPPEREXTREMITY", "ARM", "HAND", "FINGER", "SHOULDER", "ELBOW", "FOREARM", "WRIST")),
    (2, ("LOWER EXTREMITY", "LOWEREXTREMITY", "LEG", "FOOT", "THIGH", "KNEE", "ANKLE", "TOE", "CALF", "HIP")),
    (3, ("TRUNK", "TORSO", "CHEST", "BACK", "ABDOMEN", "BREAST", "FLANK", "BUTTOCK", "PELVIS")),
]
SITE_TO_DICOM = ["HEAD", "ARM", "LEG", "TRUNK", "PALM", "GENITAL"]   # used when writing test images


def is_dicom(path):
    try:
        with open(path, "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def _site_from_text(text):
    t = " " + " ".join(re.sub(r"[^A-Z]+", " ", str(text).upper()).split()) + " "
    for idx, words in _SITE_WORDS:          # whole words only, so that FOREARM does not match EAR
        if any(f" {w} " in t or f" {w}S " in t for w in words):
            return idx
    return -1


def dicom_metadata(ds):
    """Age (years or None), sex (0 male, 1 female, -1 unknown), site index (-1 unknown) and where each came from."""
    age, sex, site, src = None, -1, -1, {}
    a = str(getattr(ds, "PatientAge", "") or "")
    m = re.fullmatch(r"(\d{3})([YMWD])", a)
    if m:
        n = int(m.group(1))
        age = {"Y": n, "M": n / 12, "W": n / 52.18, "D": n / 365.25}[m.group(2)]
        src["age"] = "PatientAge"
    s = str(getattr(ds, "PatientSex", "") or "").upper()
    if s in ("M", "F"):
        sex = 0 if s == "M" else 1
        src["sex"] = "PatientSex"
    texts = []
    for item in getattr(ds, "AnatomicRegionSequence", []) or []:
        texts.append(("AnatomicRegionSequence", getattr(item, "CodeMeaning", "")))
    texts.append(("BodyPartExamined", getattr(ds, "BodyPartExamined", "")))
    for name, t in texts:
        if t and _site_from_text(t) >= 0:
            site, src["site"] = _site_from_text(t), name
            break
    return age, sex, site, src


def read_image_bgr(path):
    """Return (BGR uint8 image, pydicom dataset or None). Ordinary image files are decoded exactly as before."""
    import cv2
    if is_dicom(path):
        import pydicom
        ds = pydicom.dcmread(str(path))
        arr = ds.pixel_array
        pi = str(getattr(ds, "PhotometricInterpretation", "RGB"))
        if pi.startswith("YBR"):
            from pydicom.pixels import convert_color_space
            arr = convert_color_space(arr, pi, "RGB")
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, -1)
        if arr.dtype != np.uint8:
            arr = (255 * (arr - arr.min()) / max(1, arr.max() - arr.min())).astype(np.uint8)
        return cv2.cvtColor(np.ascontiguousarray(arr[..., :3]), cv2.COLOR_RGB2BGR), ds
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    return img, None


# ------------------------------------------------------------------------------------------------ DICOM output
def _summary_lines(r, names, classes):
    return [
        f"TRIAGE: {'SCREEN-POSITIVE (needs review)' if r['malignant_flag'] else 'screen-negative'}   "
        f"P(malignant) {r['p_mal']:.3f}, threshold {r['t_mal']:.3f}",
        f"REFERRAL: {'REFER (uncertain)' if r['refer'] else 'not referred (confident)'}   "
        f"u {r['u']:.3f}, threshold {r['tau']:.3f}",
        f"Most likely class: {names[classes[r['pred']]]} ({r['p7'][r['pred']]:.0%})",
        "AI research prototype - not a medical device - not for diagnosis",
    ]


def render_result_image(r, overlay_img, names, classes):
    """Model input | Grad-CAM overlay, with the summary burnt in below (RGB uint8)."""
    from PIL import Image, ImageDraw, ImageFont
    a = Image.fromarray(r["image"]).resize((448, 448))
    b = Image.fromarray(overlay_img).resize((448, 448))
    canvas = Image.new("RGB", (896, 448 + 120), (255, 255, 255))
    canvas.paste(a, (0, 0)); canvas.paste(b, (448, 0))
    d = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    for i, line in enumerate(_summary_lines(r, names, classes)):
        d.text((10, 448 + 8 + 27 * i), line, fill=(0, 0, 0), font=font)
    return np.asarray(canvas)


def write_dicom_sc(r, overlay_img, out_path, names, classes, src_ds=None, source_name=""):
    """Write the result as a DICOM Secondary Capture image (explicit VR little endian, uncompressed RGB)."""
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    px = render_result_image(r, overlay_img, names, classes)
    now = dt.datetime.now()
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SC_SOP_CLASS
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = pydicom.uid.PYDICOM_IMPLEMENTATION_UID
    ds = Dataset()
    ds.file_meta = meta
    # Patient and General Study modules: copied from the source DICOM so the result joins the same study
    for kw in ("PatientName", "PatientID", "PatientBirthDate", "PatientSex", "PatientAge",
               "StudyInstanceUID", "StudyDate", "StudyTime", "StudyID", "AccessionNumber",
               "ReferringPhysicianName", "StudyDescription"):
        val = getattr(src_ds, kw, None) if src_ds is not None else None
        setattr(ds, kw, val if val not in (None, "") else "")
    if not ds.StudyInstanceUID:
        ds.StudyInstanceUID = generate_uid()
    # General Series / SC Equipment / General Image / SOP Common
    ds.SOPClassUID, ds.SOPInstanceUID = SC_SOP_CLASS, meta.MediaStorageSOPInstanceUID
    ds.SeriesInstanceUID = generate_uid()
    ds.Modality = "OT"
    ds.SeriesNumber, ds.InstanceNumber = 999, 1
    ds.SeriesDescription = "TrustDerm-Net AI triage result (research prototype)"
    ds.ConversionType = "WSD"
    ds.Manufacturer = APP_NAME
    ds.SoftwareVersions = APP_VERSION
    ds.ContentDate, ds.ContentTime = now.strftime("%Y%m%d"), now.strftime("%H%M%S")
    ds.InstanceCreationDate, ds.InstanceCreationTime = ds.ContentDate, ds.ContentTime
    ds.ImageType = ["DERIVED", "SECONDARY"]
    ds.DerivationDescription = "AI analysis: model input and Grad-CAM map with burnt-in result summary"
    ds.BurnedInAnnotation = "YES"
    ds.ImageComments = " | ".join(_summary_lines(r, names, classes))[:10240]
    ds.PatientOrientation = ""
    if src_ds is not None and getattr(src_ds, "SOPInstanceUID", None):
        ref = Dataset()
        ref.ReferencedSOPClassUID = src_ds.SOPClassUID
        ref.ReferencedSOPInstanceUID = src_ds.SOPInstanceUID
        ds.SourceImageSequence = [ref]
    elif source_name:
        ds.ImageComments = (ds.ImageComments + f" | source file: {Path(source_name).name}")[:10240]
    # Image Pixel module
    ds.SamplesPerPixel, ds.PhotometricInterpretation, ds.PlanarConfiguration = 3, "RGB", 0
    ds.Rows, ds.Columns = px.shape[:2]
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    ds.PixelData = np.ascontiguousarray(px).tobytes()
    ds.save_as(str(out_path), enforce_file_format=True)
    return ds


# ------------------------------------------------------------------------------------------------ FHIR output
def _cc(code, display):
    return {"coding": [{"system": CODE_SYS, "code": code, "display": display}], "text": display}


def _qty(v):
    return {"value": round(float(v), 4), "unit": "probability", "system": "http://unitsofmeasure.org", "code": "1"}


def _attach(content_type, data, title):
    return {"contentType": content_type, "data": base64.b64encode(data).decode("ascii"), "title": title}


def fhir_bundle(r, names, classes, concept_names, concepts, text_report, cam_png=b"", source_name="",
                src_ds=None, metadata_used=None):
    """HL7 FHIR R4 Bundle (type 'collection'): DiagnosticReport + 4 Observations + Device. No Patient resource is
    created; the identifier of the source image (DICOM SOP Instance UID or file name) links the report to it."""
    now = dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")
    ids = {k: str(uuid.uuid4()) for k in ("rep", "tri", "ref", "cls", "con", "dev")}
    url = {k: f"urn:uuid:{v}" for k, v in ids.items()}
    dev = {"resourceType": "Device", "id": ids["dev"],
           "deviceName": [{"name": APP_NAME, "type": "user-friendly-name"}],
           "version": [{"value": APP_VERSION}],
           "note": [{"text": "Research prototype; not a medical device; not for diagnosis. Five-fold ensemble of a "
                             "5.6-million-parameter evidential network trained on dermoscopic images."}]}
    imaging = [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category",
                            "code": "imaging", "display": "Imaging"}]}]
    focus_note = []
    if src_ds is not None and getattr(src_ds, "SOPInstanceUID", None):
        focus_note = [{"text": f"Source DICOM SOP Instance UID {src_ds.SOPInstanceUID}; "
                               f"Study Instance UID {getattr(src_ds, 'StudyInstanceUID', '')}"}]
    elif source_name:
        focus_note = [{"text": f"Source image file: {Path(source_name).name}"}]

    def obs(key, code, display, **extra):
        o = {"resourceType": "Observation", "id": ids[key], "status": "preliminary", "category": imaging,
             "code": _cc(code, display), "effectiveDateTime": now, "issued": now,
             "device": {"reference": url["dev"]}}
        if focus_note:
            o["note"] = focus_note
        o.update(extra)
        return o
    tri = obs("tri", "triage", "Skin lesion malignancy triage",
              valueCodeableConcept=_cc("screen-positive" if r["malignant_flag"] else "screen-negative",
                                       "Screen-positive: needs review" if r["malignant_flag"] else "Screen-negative"),
              component=[{"code": _cc("p-malignant", "Probability of malignancy"), "valueQuantity": _qty(r["p_mal"])},
                         {"code": _cc("t-mal", "Triage threshold (95% validation sensitivity)"),
                          "valueQuantity": _qty(r["t_mal"])}])
    ref = obs("ref", "referral", "Uncertainty-based referral", valueBoolean=bool(r["refer"]),
              component=[{"code": _cc("u", "Evidential uncertainty u"), "valueQuantity": _qty(r["u"])},
                         {"code": _cc("tau-u", "Referral threshold (80% validation coverage)"),
                          "valueQuantity": _qty(r["tau"])}])
    cls = obs("cls", "class-probabilities", "Seven-class lesion probabilities",
              valueCodeableConcept=_cc(classes[r["pred"]], names[classes[r["pred"]]]),
              component=[{"code": _cc(c, names[c]), "valueQuantity": _qty(p)} for c, p in zip(classes, r["p7"])])
    con = obs("con", "seven-point-concepts", "Seven-point checklist concept probabilities",
              component=[{"code": _cc(c, concept_names[c]), "valueQuantity": _qty(p)}
                         for c, p in zip(concepts, r["concepts"])])
    conclusion = (f"{'Screen-positive (needs review)' if r['malignant_flag'] else 'Screen-negative'}; "
                  f"{'refer to a dermatologist (uncertain)' if r['refer'] else 'model confident'}; "
                  f"most likely {names[classes[r['pred']]]} ({r['p7'][r['pred']]:.0%}). "
                  f"AI research prototype output, not a diagnosis.")
    if metadata_used:
        conclusion += " Patient data used: " + ", ".join(f"{k} from {v}" for k, v in metadata_used.items()) + "."
    forms = [_attach("text/plain; charset=utf-8", text_report.encode("utf-8"), "Text report")]
    if cam_png:
        forms.append(_attach("image/png", cam_png, "Grad-CAM map"))
    rep = {"resourceType": "DiagnosticReport", "id": ids["rep"], "status": "preliminary",
           "code": _cc("ai-skin-lesion-triage", "AI-based skin lesion triage (research prototype)"),
           "effectiveDateTime": now, "issued": now,
           "result": [{"reference": url[k]} for k in ("tri", "ref", "cls", "con")],
           "conclusion": conclusion, "presentedForm": forms}
    entries = [rep, tri, ref, cls, con, dev]
    keys = ["rep", "tri", "ref", "cls", "con", "dev"]
    return {"resourceType": "Bundle", "id": str(uuid.uuid4()), "type": "collection", "timestamp": now,
            "entry": [{"fullUrl": url[k], "resource": e} for k, e in zip(keys, entries)]}


def check_fhir_bundle(b):
    """Structural check of the elements this module writes (FHIR R4 cardinalities and internal references).
    Returns a list of problems; empty means the check passed. It is not a full FHIR validation."""
    p = []
    if b.get("resourceType") != "Bundle" or b.get("type") != "collection":
        p.append("Bundle.resourceType/type")
    full = {e.get("fullUrl") for e in b.get("entry", [])}
    for e in b.get("entry", []):
        res = e.get("resource", {})
        rt = res.get("resourceType")
        if not str(e.get("fullUrl", "")).startswith("urn:uuid:"):
            p.append(f"{rt}: fullUrl")
        if rt in ("Observation", "DiagnosticReport"):
            if res.get("status") not in ("registered", "partial", "preliminary", "final", "amended", "corrected",
                                         "cancelled", "entered-in-error", "unknown"):
                p.append(f"{rt}: status")
            if not res.get("code", {}).get("coding"):
                p.append(f"{rt}: code")
        if rt == "Observation":
            vals = [k for k in res if k.startswith("value")]
            if len(vals) > 1:
                p.append("Observation: more than one value[x]")
            for c in res.get("component", []):
                if not c.get("code") or not any(k.startswith("value") for k in c):
                    p.append("Observation.component: code/value")
        for ref in ([res.get("device", {})] + res.get("result", [])):
            r = ref.get("reference") if isinstance(ref, dict) else None
            if r and r not in full:
                p.append(f"{rt}: unresolved reference {r}")
        if rt == "DiagnosticReport":
            for f in res.get("presentedForm", []):
                try:
                    base64.b64decode(f["data"], validate=True)
                except Exception:
                    p.append("DiagnosticReport.presentedForm: base64")
    try:
        json.loads(json.dumps(b))
    except Exception:
        p.append("not JSON-serialisable")
    return p


def png_bytes(arr):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()
