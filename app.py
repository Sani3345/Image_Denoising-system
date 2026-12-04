"""ClearPix AI - faculty demonstration app for the Residual U-Net project."""
from pathlib import Path
import io
import time
import numpy as np
import streamlit as st
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import pandas as pd

from residual_unet import ResidualUNet

st.set_page_config(page_title="ClearPix AI | Image Restoration", page_icon="✦", layout="wide")
st.markdown("""
<style>
.stApp {background: #0b1020; color: #eef2ff;}
[data-testid="stSidebar"] {background: #111a30;}
.block-container {padding-top: 2rem; max-width: 1440px;}
.hero {padding: 1.5rem 1.8rem; border: 1px solid #273653; border-radius: 18px; background: linear-gradient(120deg,#172544,#171b35);}
.kicker {color:#a5b4fc; letter-spacing:.12em; font-size:.78rem; font-weight:700;}
.muted {color:#a8b3ca;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model(path, mtime):
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    checkpoint = torch.load(path, map_location=device)
    base = checkpoint.get("base_channels", 48) if isinstance(checkpoint, dict) else 48
    model = ResidualUNet(base_channels=base).to(device)
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    model.eval()
    return model, device, checkpoint

st.markdown('<div class="hero"><div class="kicker">AI-POWERED IMAGE RESTORATION</div><h1>ClearPix AI</h1><p class="muted">Residual Block-Based U-Net · Real-world image denoising</p></div>', unsafe_allow_html=True)
with st.sidebar:
    st.title("Project panel")
    st.caption("Stage-II demonstration")
    checkpoint_path = st.text_input("Checkpoint path", "checkpoints/best_residual_unet.pth")
    st.divider()
    st.markdown("**Model configuration**")
    st.write("Architecture: Residual U-Net")
    st.write("Training dataset: DND")
    st.write("Loss: 0.8 Charbonnier + 0.2 SSIM loss")
    st.write("Optimizer: AdamW")
    st.write("Scheduler: Cosine Annealing")
    st.write("Training target: 80 epochs")

left, right = st.columns([1.05, 1])
with left:
    st.subheader("1 · Upload image")
    uploaded = st.file_uploader("Choose a noisy RGB image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
    reference_file = st.file_uploader("Optional clean reference (enables MSE / PSNR / SSIM)", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], key="reference")
    run = st.button("✨ Restore image", type="primary", use_container_width=True, disabled=uploaded is None)
with right:
    st.subheader("2 · Model status")
    cp = Path(checkpoint_path)
    if cp.is_file():
        st.success("Checkpoint file found")
        try:
            model, device, checkpoint = load_model(str(cp.resolve()), cp.stat().st_mtime)
            st.write(f"Compute device: **{device}**")
            if isinstance(checkpoint, dict):
                st.write(f"Best checkpoint epoch: **{checkpoint.get('epoch', 'not recorded')}**")
                if checkpoint.get("best_val_psnr") is not None:
                    st.write(f"Best validation PSNR: **{checkpoint['best_val_psnr']:.2f} dB**")
        except Exception as e:
            st.error(f"Could not load checkpoint: {e}")
            model = None
    else:
        st.warning("No trained Residual U-Net checkpoint found yet.")
        st.caption("Train the report-aligned model first using train_residual_unet.py.")
        model = None

if run:
    if model is None:
        st.error("A compatible Residual U-Net checkpoint is required before inference.")
    else:
        image = Image.open(uploaded).convert("RGB")
        original_size = image.size
        tensor = TF.to_tensor(image)
        h, w = tensor.shape[-2:]
        pad_h, pad_w = (-h) % 16, (-w) % 16
        padded = torch.nn.functional.pad(tensor.unsqueeze(0), (0, pad_w, 0, pad_h), mode="reflect")
        start = time.perf_counter()
        with torch.inference_mode():
            restored = model(padded.to(device)).cpu()[0, :, :h, :w].clamp(0, 1)
        elapsed = time.perf_counter() - start
        output_image = TF.to_pil_image(restored)
        st.session_state["result"] = (image, output_image, elapsed, original_size)
        if reference_file is not None:
            ref = Image.open(reference_file).convert("RGB").resize(original_size)
            a = np.asarray(ref).astype(np.float32) / 255.0
            n = np.asarray(image).astype(np.float32) / 255.0
            d = np.asarray(output_image).astype(np.float32) / 255.0
            st.session_state["metrics"] = {
                "Noisy MSE": float(np.mean((n-a)**2)),
                "Restored MSE": float(np.mean((d-a)**2)),
                "Noisy PSNR": float(peak_signal_noise_ratio(a,n,data_range=1.0)),
                "Restored PSNR": float(peak_signal_noise_ratio(a,d,data_range=1.0)),
                "Noisy SSIM": float(structural_similarity(a,n,channel_axis=2,data_range=1.0)),
                "Restored SSIM": float(structural_similarity(a,d,channel_axis=2,data_range=1.0)),
            }
        else:
            st.session_state.pop("metrics", None)

if "result" in st.session_state:
    original, restored, elapsed, size = st.session_state["result"]
    st.divider()
    st.subheader("3 · Restoration result")
    c1, c2 = st.columns(2)
    with c1:
        st.image(original, caption="Noisy input", use_container_width=True)
    with c2:
        st.image(restored, caption="Residual U-Net output", use_container_width=True)
    a,b,c = st.columns(3)
    a.metric("Image dimensions", f"{size[0]} × {size[1]}")
    b.metric("Inference time", f"{elapsed:.3f} s")
    c.metric("Output format", "RGB")
    buf = io.BytesIO()
    restored.save(buf, format="PNG")
    st.download_button("Download restored image", buf.getvalue(), "clearpix_restored.png", "image/png")
    if "metrics" in st.session_state:
        st.subheader("Reference-based quality evaluation")
        st.caption("These values are calculated from the clean reference image supplied above.")
        m = st.session_state["metrics"]
        cols = st.columns(3)
        cols[0].metric("PSNR", f"{m['Noisy PSNR']:.2f} → {m['Restored PSNR']:.2f} dB")
        cols[1].metric("SSIM", f"{m['Noisy SSIM']:.4f} → {m['Restored SSIM']:.4f}")
        cols[2].metric("MSE", f"{m['Noisy MSE']:.5f} → {m['Restored MSE']:.5f}")
    else:
        st.info("No clean reference supplied. Image-quality metrics are not displayed because they cannot be measured reliably without ground truth.")

history = Path("checkpoints/training_history.csv")
if history.is_file():
    st.divider()
    st.subheader("Training history")
    df = pd.read_csv(history)
    st.line_chart(df.set_index("epoch")[["train_loss", "val_loss"]])
    st.line_chart(df.set_index("epoch")[["val_psnr", "val_ssim"]])
    st.caption("Curves are loaded from the actual training log, not illustrative sample data.")

st.divider()
st.caption("Project implementation follows the Residual Block-Based U-Net methodology in the Stage-II report. Reported experimental averages are not substituted for measurements on a newly uploaded image.")
