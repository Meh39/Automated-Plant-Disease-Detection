from pathlib import Path
import json
import hashlib
import time
import csv
import io

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
import matplotlib.cm as cm


# ---------------------------------------------------------------------
# Paths and configuration
# Expected project layout:
# p12/
#   app.py
#   artifacts/
#     class_to_idx.json
#     models/resnet50_finetuned_best.pt
# ---------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "artifacts" / "models" / "resnet50_finetuned_best.pt"
CLASS_MAP_PATH = PROJECT_DIR / "artifacts" / "class_to_idx.json"
IMAGE_SIZE = 224

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

INFERENCE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def pretty_label(label: str) -> str:
    """Convert the dataset's folder label into a readable display label."""
    return label.replace("__", " - ").replace("_", " ").strip()


def recommendation_for(label: str) -> str:
    """Conservative, non-chemical next steps; not a pesticide prescription."""
    lower = label.lower()
    if "healthy" in lower:
        return (
            "The model classified this leaf as healthy. Continue routine crop "
            "monitoring, maintain good sanitation, and check other leaves and "
            "the whole plant regularly."
        )
    if "bacterial_spot" in lower:
        return (
            "Remove heavily affected plant material where practical, avoid "
            "handling plants while foliage is wet, reduce overhead watering, "
            "and improve airflow. Confirm the diagnosis locally before choosing "
            "any treatment."
        )
    if "late_blight" in lower:
        return (
            "Inspect nearby plants promptly, remove and safely dispose of "
            "severely affected material, avoid wet foliage and overhead "
            "irrigation, and seek local agricultural advice because this disease "
            "can spread rapidly in favourable conditions."
        )
    if "early_blight" in lower:
        return (
            "Remove affected lower leaves, avoid splashing soil onto foliage, "
            "water at the base, rotate crops where possible, and monitor the "
            "plant for progression."
        )
    if "leaf_mold" in lower:
        return (
            "Improve ventilation and spacing, avoid prolonged leaf wetness, "
            "water at the soil level, and remove badly affected leaves using "
            "clean tools."
        )
    if "septoria" in lower:
        return (
            "Remove affected lower leaves, avoid overhead watering and soil "
            "splash, keep foliage as dry as practical, and clean tools and "
            "hands after handling infected plants."
        )
    if "spider_mites" in lower:
        return (
            "Inspect leaf undersides for mites and webbing, isolate affected "
            "plants if feasible, reduce dust and plant stress, and seek local "
            "extension guidance on suitable control options."
        )
    if "target_spot" in lower:
        return (
            "Remove badly affected leaves, reduce leaf wetness, improve airflow, "
            "avoid overhead irrigation, and monitor nearby plants."
        )
    if "yellowleaf" in lower or "curl_virus" in lower:
        return (
            "Check for insect vectors such as whiteflies, remove severely "
            "affected plants when advised locally, control weeds around the "
            "crop, and seek agricultural-extension guidance. Viral diseases "
            "cannot be cured by treating the leaf."
        )
    if "mosaic_virus" in lower:
        return (
            "Avoid handling healthy plants immediately after affected plants, "
            "clean tools, control weeds and possible vectors, and seek local "
            "agricultural guidance. Do not rely on a leaf spray to cure a virus."
        )
    return (
        "Treat this as a screening result only. Inspect the whole plant and "
        "nearby plants, take clear additional photos, and confirm the diagnosis "
        "with a local agricultural expert before taking treatment action."
    )


@st.cache_resource(show_spinner="Loading the trained ResNet50 model...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}\n"
            "Place resnet50_finetuned_best.pt in artifacts/models/."
        )
    if not CLASS_MAP_PATH.exists():
        raise FileNotFoundError(
            f"Class mapping not found: {CLASS_MAP_PATH}\n"
            "Place class_to_idx.json in artifacts/."
        )

    with CLASS_MAP_PATH.open("r", encoding="utf-8") as file:
        class_to_idx = json.load(file)
    idx_to_class = {int(index): name for name, index in class_to_idx.items()}

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))

    # The checkpoint is a locally generated project artifact.
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model, idx_to_class


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self.forward_handle = target_layer.register_forward_hook(self._save_activation)
        self.backward_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, class_index):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        score = logits[:, class_index].sum()
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=input_tensor.shape[-2:],
            mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()


def make_gradcam(model, input_tensor, class_index, original_image):
    gradcam = GradCAM(model, model.layer4[-1])
    try:
        heatmap = gradcam.generate(input_tensor, class_index)
    finally:
        gradcam.close()

    rgb = np.asarray(original_image.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32) / 255.0
    heat = cm.jet(heatmap)[..., :3]
    overlay = np.clip(0.55 * rgb + 0.45 * heat, 0, 1)
    return heatmap, overlay


# ---------------------------------------------------------------------
# Streamlit interface — Verdant UI v3
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Verdant | Plant Health Screening",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Session-level system measurements (not a formal usability score).
st.session_state.setdefault("session_started_at", time.time())
st.session_state.setdefault("performance_records", [])
st.session_state.setdefault("recorded_uploads", set())

# A new browser session starts in dark mode. The user's selection is kept
# for the duration of the active Streamlit session.
st.session_state.setdefault("dark_mode", True)

with st.sidebar:
    st.markdown(
        "<div class='brand-lockup'><div class='brand-symbol'>✳</div>"
        "<div><div class='brand-title'>VERDANT</div>"
        "<div class='brand-subtitle'>PLANT HEALTH SCREENING</div></div></div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div class='sidebar-rule'></div>", unsafe_allow_html=True)
    st.markdown("<div class='side-label'>APPEARANCE</div>", unsafe_allow_html=True)
    st.toggle("Dark mode", key="dark_mode", help="Switch between dark and light appearance.")
    dark = st.session_state.dark_mode

# Theme tokens are applied to the full Streamlit page and its sidebar.
if dark:
    theme = {
        "canvas": "#0c1210", "surface": "#131d19", "surface2": "#19251f",
        "sidebar": "#101a16", "ink": "#edf4ef", "muted": "#9aaba1",
        "line": "#293a31", "accent": "#8ed0a8", "accent_bg": "#1c3528",
        "upload": "#17251e", "shadow": "rgba(0,0,0,.18)",
        "alert_text": "#e8f1eb", "metric": "#f2f7f3",
    }
else:
    theme = {
        # A soft botanical green palette: enough contrast to distinguish
        # the page, cards, sidebar and upload area without looking mint-white.
        "canvas": "#e5eee6", "surface": "#f7faf6", "surface2": "#d7e5d9",
        "sidebar": "#d5e3d7", "ink": "#172b20", "muted": "#4d6655",
        "line": "#9fb9a5", "accent": "#185c3c", "accent_bg": "#c4ddca",
        "upload": "#edf5ee", "shadow": "rgba(20,50,30,.09)",
        "alert_text": "#172b20", "metric": "#12452d",
    }

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root {{
 --canvas:{theme['canvas']}; --surface:{theme['surface']}; --surface2:{theme['surface2']};
 --sidebar:{theme['sidebar']}; --ink:{theme['ink']}; --muted:{theme['muted']};
 --line:{theme['line']}; --accent:{theme['accent']}; --accent-bg:{theme['accent_bg']};
 --upload:{theme['upload']}; --shadow:{theme['shadow']}; --metric:{theme['metric']};
}}
html, body, [class*="css"] {{ font-family:'DM Sans',sans-serif; }}
.stApp {{ background:var(--canvas); color:var(--ink); }}
[data-testid="stHeader"] {{ background:var(--canvas); }}
.block-container {{ max-width:1200px; padding-top:2.25rem; padding-bottom:3.5rem; }}
[data-testid="stSidebar"] {{ background:var(--sidebar); border-right:1px solid var(--line); }}
[data-testid="stSidebar"] > div:first-child {{ padding-top:1.5rem; }}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {{ color:var(--ink); }}
h1,h2,h3 {{ font-family:'Manrope',sans-serif; color:var(--ink); letter-spacing:-.035em; }}
p,li {{ color:var(--ink); }}
small, .muted {{ color:var(--muted) !important; }}
.brand-lockup {{ display:flex; align-items:center; gap:12px; padding:5px 2px 12px; }}
.brand-symbol {{ width:43px; height:43px; display:grid; place-items:center; border-radius:14px; background:var(--accent); color:var(--canvas); font-size:25px; }}
.brand-title {{ font:800 1.03rem 'Manrope',sans-serif; letter-spacing:.13em; color:var(--ink); }}
.brand-subtitle {{ color:var(--muted); font-size:.62rem; letter-spacing:.12em; margin-top:2px; }}
.sidebar-rule {{ height:1px; background:var(--line); margin:10px 0 20px; }}
.side-label,.eyebrow,.section-kicker {{ color:var(--accent); font-size:.68rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; }}
.side-label {{ margin-bottom:8px; }}
.side-heading {{ color:var(--ink); font:700 .91rem 'Manrope',sans-serif; margin:18px 0 8px; }}
.side-detail {{ color:var(--muted); font-size:.83rem; line-height:1.55; margin:5px 0; }}
.side-detail b {{ color:var(--ink); }}
.side-chip {{ display:inline-block; border:1px solid var(--line); background:var(--surface2); border-radius:7px; padding:3px 7px; color:var(--accent); font-size:.72rem; font-weight:700; }}
.hero-wrap {{ padding:8px 0 22px; }}
.hero-title {{ color:var(--ink); font:800 clamp(2.2rem,4.3vw,3.45rem)/1.08 'Manrope',sans-serif; letter-spacing:-.06em; margin:12px 0 13px; }}
.hero-copy {{ color:var(--muted); font-size:1rem; line-height:1.7; max-width:720px; }}
.status-pill {{ display:inline-block; border:1px solid var(--line); border-radius:999px; padding:7px 12px; color:var(--accent); background:var(--accent-bg); font-size:.72rem; font-weight:700; white-space:nowrap; }}
.section-kicker {{ margin:4px 0 7px; }}
[data-testid="stVerticalBlockBorderWrapper"] {{
 background:var(--surface) !important; border:1.5px solid var(--line) !important;
 border-radius:16px !important; box-shadow:0 5px 18px var(--shadow) !important;
}}
[data-testid="stVerticalBlockBorderWrapper"] > div {{ border-radius:16px; }}
[data-testid="stFileUploader"] section {{
 background:var(--upload) !important; border:1.5px dashed var(--line) !important; border-radius:14px !important;
}}
[data-testid="stFileUploader"] section:hover {{ border-color:var(--accent) !important; }}
[data-testid="stFileUploader"] button {{
 background:var(--surface2) !important; color:var(--ink) !important; border:1px solid var(--line) !important;
}}
[data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span {{ color:var(--muted) !important; }}
[data-testid="stMetric"] {{
 background:var(--surface2) !important; border:1px solid var(--line) !important;
 border-radius:13px !important; padding:13px 15px !important;
}}
[data-testid="stMetricLabel"] {{ color:var(--muted) !important; }}
[data-testid="stMetricValue"] {{ color:var(--metric) !important; font-family:'Manrope',sans-serif; }}
[data-testid="stProgressBar"] > div {{ background:var(--surface2) !important; }}
[data-testid="stProgressBar"] > div > div {{ background:var(--accent) !important; }}
[data-testid="stAlert"] {{ border-radius:12px !important; border:1px solid var(--line) !important; }}
[data-testid="stAlert"] p, [data-testid="stAlert"] span {{ color:var(--ink) !important; }}
.top-row {{ display:flex; justify-content:space-between; align-items:center; gap:10px; padding:8px 0; border-bottom:1px solid var(--line); color:var(--ink); font-size:.86rem; }}
.top-row:last-child {{ border-bottom:0; }}
.top-row strong {{ color:var(--accent); white-space:nowrap; }}
.helper {{ color:var(--muted); font-size:.84rem; line-height:1.6; }}
.footer-note {{ border-top:1px solid var(--line); margin-top:34px; padding-top:17px; color:var(--muted); font-size:.79rem; line-height:1.65; }}
.st-key-workflow_step_one, .st-key-workflow_step_two, .st-key-workflow_step_three {{
 min-height:164px !important; height:164px !important;
}}
.st-key-workflow_step_one [data-testid="stVerticalBlockBorderWrapper"],
.st-key-workflow_step_two [data-testid="stVerticalBlockBorderWrapper"],
.st-key-workflow_step_three [data-testid="stVerticalBlockBorderWrapper"] {{
 min-height:164px !important; height:164px !important;
}}
.st-key-workflow_step_one h3, .st-key-workflow_step_two h3, .st-key-workflow_step_three h3 {{ min-height:2.4rem; }}
div[data-testid="stButton"] button {{ border-radius:10px; }}
@media(max-width:760px) {{
 .block-container {{ padding:1.2rem 1rem 2.5rem; }}
 .hero-title {{ font-size:2.25rem; }}
 .st-key-workflow_step_one, .st-key-workflow_step_two, .st-key-workflow_step_three,
 .st-key-workflow_step_one [data-testid="stVerticalBlockBorderWrapper"],
 .st-key-workflow_step_two [data-testid="stVerticalBlockBorderWrapper"],
 .st-key-workflow_step_three [data-testid="stVerticalBlockBorderWrapper"] {{
   min-height:0 !important; height:auto !important;
 }}
}}
</style>
""", unsafe_allow_html=True)

# Sidebar details: concise, grouped, and secondary to the screening workflow.
with st.sidebar:
    st.markdown("<div class='side-heading'>MODEL DETAILS</div>", unsafe_allow_html=True)
    st.markdown("<div class='side-detail'><b>Architecture</b><br>ResNet50 · transfer learning</div>", unsafe_allow_html=True)
    st.markdown("<div class='side-detail'><b>Input resolution</b><br>224 × 224 pixels</div>", unsafe_allow_html=True)
    st.markdown("<div class='side-detail'><b>Coverage</b><br>15 PlantVillage categories</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='side-detail'><b>Inference device</b><br><span class='side-chip'>{str(DEVICE).upper()}</span></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-rule'></div>", unsafe_allow_html=True)
    st.markdown("<div class='side-heading'>PHOTO TIPS</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='side-detail'>01 &nbsp; Use a clear, well-lit photograph.<br>"
        "02 &nbsp; Keep one leaf in focus.<br>03 &nbsp; Avoid heavy shadows and overlap.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div class='sidebar-rule'></div>", unsafe_allow_html=True)
    st.caption("A research screening tool — not a confirmed diagnosis or a substitute for local agricultural advice.")

# Main product header.
head_a, head_b = st.columns([5, 1.35], vertical_alignment="center")
with head_a:
    st.markdown(
        "<div class='hero-wrap'><div class='eyebrow'>COMPUTER VISION &nbsp;·&nbsp; CROP HEALTH</div>"
        "<div class='hero-title'>A clearer first look<br>at plant health.</div>"
        "<div class='hero-copy'>Screen a leaf photograph for selected plant diseases, understand the model's prediction, "
        "and explore the image regions that influenced its result.</div></div>",
        unsafe_allow_html=True,
    )
with head_b:
    st.markdown("<div style='text-align:right'><span class='status-pill'>RESEARCH PREVIEW</span></div>", unsafe_allow_html=True)

app_tab, metrics_tab = st.tabs(["🌿 Plant screening", "📊 System metrics"])

with app_tab:
    st.markdown("<div class='section-kicker'>01 / IMAGE INPUT</div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("Upload a leaf photograph")
        st.markdown("<div class='helper'>JPG or PNG · A single, sharply focused leaf gives the model the clearest input.</div>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Choose a leaf image", type=["jpg", "jpeg", "png"],
            help="Use a well-lit image with the leaf clearly visible.",
            label_visibility="collapsed",
        )

    if uploaded_file is not None:
        request_started = time.perf_counter()
        upload_bytes = len(uploaded_file.getvalue())
        upload_hash = hashlib.sha256(uploaded_file.getvalue()).hexdigest()

        preprocess_started = time.perf_counter()
        try:
            image = Image.open(uploaded_file).convert("RGB")
        except Exception:
            st.error("This file could not be opened as an image. Please try another JPG or PNG file.")
            st.stop()
        preprocessing_time = time.perf_counter() - preprocess_started

        model_load_started = time.perf_counter()
        try:
            model, idx_to_class = load_model()
        except Exception as exc:
            st.error(f"The trained model could not be loaded: {exc}")
            st.stop()
        model_load_time = time.perf_counter() - model_load_started

        tensor_started = time.perf_counter()
        input_tensor = INFERENCE_TRANSFORM(image).unsqueeze(0).to(DEVICE)
        preprocessing_time += time.perf_counter() - tensor_started

        inference_started = time.perf_counter()
        with st.spinner("Analysing the image…"):
            with torch.no_grad():
                logits = model(input_tensor)
                probabilities = torch.softmax(logits, dim=1)[0]
                top_probabilities, top_indices = torch.topk(probabilities, k=min(3, len(idx_to_class)))
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        inference_time = time.perf_counter() - inference_started

        predicted_idx = int(top_indices[0].item())
        predicted_label = idx_to_class[predicted_idx]
        confidence = float(top_probabilities[0].item())

        st.markdown("<div class='section-kicker'>02 / SCREENING RESULT</div>", unsafe_allow_html=True)
        image_col, result_col = st.columns([1.02, 1], gap="large")
        with image_col:
            with st.container(border=True):
                st.markdown("**UPLOADED IMAGE**")
                st.image(image, use_container_width=True)
                st.caption(f"{image.width} × {image.height} px  ·  {uploaded_file.name}")
        with result_col:
            with st.container(border=True):
                st.markdown("<div class='section-kicker'>MODEL PREDICTION</div>", unsafe_allow_html=True)
                st.markdown(f"### {pretty_label(predicted_label)}")
                st.metric("Prediction confidence", f"{confidence:.1%}")
                st.progress(confidence)
                if confidence < 0.60:
                    st.warning("Low confidence. Treat this result as uncertain and seek another image or expert confirmation.")
                elif confidence < 0.85:
                    st.warning("Moderate confidence. Confirm the result before making crop-management decisions.")
                else:
                    st.success("High model confidence for this image. This remains a screening result, not a confirmed diagnosis.")
                st.markdown("**Other likely classes**")
                for probability, index in zip(top_probabilities.tolist(), top_indices.tolist()):
                    label = pretty_label(idx_to_class[int(index)])
                    st.markdown(
                        f"<div class='top-row'><span>{label}</span><strong>{probability:.1%}</strong></div>",
                        unsafe_allow_html=True,
                    )

        st.markdown("<div class='section-kicker'>03 / VISUAL EXPLANATION</div>", unsafe_allow_html=True)
        st.subheader("Where did the model focus?")
        st.markdown("<div class='helper'>Grad-CAM highlights image regions that influenced the selected prediction. It does not prove the biological cause of a symptom.</div>", unsafe_allow_html=True)
        gradcam_time = None
        try:
            gradcam_started = time.perf_counter()
            heatmap, overlay = make_gradcam(model, input_tensor, predicted_idx, image)
            gradcam_time = time.perf_counter() - gradcam_started
            cam_a, cam_b, cam_c = st.columns(3, gap="medium")
            with cam_a:
                with st.container(border=True):
                    st.image(image.resize((IMAGE_SIZE, IMAGE_SIZE)), caption="Original leaf", use_container_width=True)
            with cam_b:
                with st.container(border=True):
                    st.image(heatmap, caption="Activation heatmap", clamp=True, use_container_width=True)
            with cam_c:
                with st.container(border=True):
                    st.image(overlay, caption="Heatmap overlay", use_container_width=True)
        except Exception as exc:
            st.warning(f"Grad-CAM could not be generated for this image: {exc}")

        total_processing_time = time.perf_counter() - request_started
        if upload_hash not in st.session_state.recorded_uploads:
            st.session_state.performance_records.append({
                "file": uploaded_file.name,
                "size_kb": upload_bytes / 1024,
                "image_dimensions": f"{image.width} × {image.height}",
                "prediction": pretty_label(predicted_label),
                "confidence_pct": confidence * 100,
                "preprocessing_ms": preprocessing_time * 1000,
                "model_load_ms": model_load_time * 1000,
                "inference_ms": inference_time * 1000,
                "gradcam_ms": gradcam_time * 1000 if gradcam_time is not None else None,
                "total_ms": total_processing_time * 1000,
                "gradcam_status": "Success" if gradcam_time is not None else "Failed",
            })
            st.session_state.recorded_uploads.add(upload_hash)

        st.markdown("<div class='section-kicker'>04 / NEXT STEPS</div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.subheader("Suggested next steps")
            st.write(recommendation_for(predicted_label))
        st.warning(
            "These are general crop-hygiene suggestions, not pesticide or fertilizer prescriptions. "
            "Confirm the disease and consult local agricultural-extension guidance before applying any treatment."
        )
    else:
        st.markdown("<div class='section-kicker'>HOW IT WORKS</div>", unsafe_allow_html=True)
        step1, step2, step3 = st.columns(3, gap="medium")
        with step1:
            with st.container(border=True, key="workflow_step_one"):
                st.markdown("<div class='section-kicker'>01</div>", unsafe_allow_html=True)
                st.markdown("### Add a photo")
                st.markdown("<div class='helper'>Upload a clear JPG or PNG image of a plant leaf.</div>", unsafe_allow_html=True)
        with step2:
            with st.container(border=True, key="workflow_step_two"):
                st.markdown("<div class='section-kicker'>02</div>", unsafe_allow_html=True)
                st.markdown("### Review the result")
                st.markdown("<div class='helper'>See the predicted class, confidence and alternative predictions.</div>", unsafe_allow_html=True)
        with step3:
            with st.container(border=True, key="workflow_step_three"):
                st.markdown("<div class='section-kicker'>03</div>", unsafe_allow_html=True)
                st.markdown("### Explore the evidence")
                st.markdown("<div class='helper'>Inspect the Grad-CAM visualization and general next steps.</div>", unsafe_allow_html=True)


    st.markdown(
        "<div class='footer-note'><b>IMPORTANT LIMITATIONS.</b> This research prototype was trained on a "
        "15-class subset of the PlantVillage dataset. It cannot identify diseases outside those classes. "
        "PlantVillage images are relatively controlled; field photographs can differ in lighting, background, "
        "camera quality and disease severity. Do not use this tool as the sole basis for treatment decisions.</div>",
        unsafe_allow_html=True,
    )

with metrics_tab:
    st.title("System performance & usability")
    st.caption("Measurements collected during this browser session. Upload different images in the Plant screening tab to build a sample.")

    records = st.session_state.performance_records
    session_minutes = (time.time() - st.session_state.session_started_at) / 60

    st.subheader("Runtime environment")
    env_a, env_b, env_c = st.columns(3)
    env_a.metric("Inference device", str(DEVICE).upper())
    env_b.metric("Model", "ResNet50")
    env_c.metric("Session duration", f"{session_minutes:.1f} min")

    if records:
        import statistics

        def avg(field):
            values = [r[field] for r in records if r.get(field) is not None]
            return statistics.mean(values) if values else None

        st.subheader("Measured performance")
        m1, m2, m3 = st.columns(3)
        m1.metric("Average inference", f"{avg('inference_ms'):.2f} ms")
        m2.metric("Average Grad-CAM", f"{avg('gradcam_ms'):.2f} ms" if avg("gradcam_ms") is not None else "N/A")
        m3.metric("Average total processing", f"{avg('total_ms'):.2f} ms")

        m4, m5, m6 = st.columns(3)
        m4.metric("Average preprocessing", f"{avg('preprocessing_ms'):.2f} ms")
        m5.metric("Average model-load call", f"{avg('model_load_ms'):.2f} ms")
        m6.metric("Images tested", str(len(records)))

        st.subheader("Individual test runs")
        st.dataframe(
            [{
                "Image": r["file"],
                "Size (KB)": round(r["size_kb"], 1),
                "Dimensions": r["image_dimensions"],
                "Prediction": r["prediction"],
                "Confidence (%)": round(r["confidence_pct"], 2),
                "Preprocess (ms)": round(r["preprocessing_ms"], 2),
                "Model load call (ms)": round(r["model_load_ms"], 2),
                "Inference (ms)": round(r["inference_ms"], 2),
                "Grad-CAM (ms)": round(r["gradcam_ms"], 2) if r["gradcam_ms"] is not None else None,
                "Total (ms)": round(r["total_ms"], 2),
                "Grad-CAM status": r["gradcam_status"],
            } for r in records],
            use_container_width=True,
            hide_index=True,
        )
        csv_buffer = io.StringIO()
        writer = csv.DictWriter(csv_buffer, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
        st.download_button(
            "Download performance measurements (CSV)",
            data=csv_buffer.getvalue().encode("utf-8"),
            file_name="verdant_performance_metrics.csv",
            mime="text/csv",
        )
    else:
        st.info("No measurements yet. Switch to Plant screening and upload a leaf image.")

    st.divider()
    st.subheader("Usability evaluation")
    st.write(
        "The application cannot objectively score user-friendliness by itself. "
        "Use the checklist below during a walkthrough or ask a few people to complete the task."
    )
    st.markdown(
        "- Was the upload control easy to find?\n"
        "- Was the prediction and confidence understandable?\n"
        "- Could the user locate the Grad-CAM explanation?\n"
        "- Were the suggested next steps clear?\n"
        "- Could the task be completed without assistance?"
    )
    st.warning(
        "Timings depend on the cloud instance, image size, model warm-up and network/browser conditions. "
        "The model-load call may be near zero after Streamlit's resource cache is warm. "
        "These are session measurements, not a controlled benchmark or formal user study."
    )
