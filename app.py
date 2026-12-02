"""Plot Digitizer: extract x-y data from an image of a graph."""

import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")


def load_image(uploaded_file):
    """Open an uploaded image and convert it to a standard RGB picture.

    Parameters
    ----------
    uploaded_file : UploadedFile
        The file object returned by ``st.file_uploader``.

    Returns
    -------
    PIL.Image.Image
        The image in RGB mode (3 colour channels, 0-255 each).
    """
    img = Image.open(uploaded_file)
    img.seek(0)  # animated GIFs / multi-page TIFFs: use the first frame

    # 16-bit and 32-bit greyscale (common in scientific TIFFs):
    # stretch the values into the normal 0-255 range.
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        values = np.array(img, dtype=float)
        low, high = values.min(), values.max()
        if high > low:
            values = (values - low) / (high - low) * 255
        img = Image.fromarray(values.astype("uint8"))

    # Transparent images: put them on a white background,
    # otherwise the transparent parts turn black.
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, "white")
        img = Image.alpha_composite(background, img)

    return img.convert("RGB")


# ---------- Sidebar ----------
st.sidebar.title("📈 Plot Digitizer")
st.sidebar.markdown("**Step 1:** Upload an image of a graph")

uploaded_file = st.sidebar.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg", "gif", "tif", "tiff"],
)

# ---------- Main area ----------
if uploaded_file is None:
    st.title("Plot Digitizer")
    st.info("👈 Start by uploading an image of a graph in the sidebar.")
    st.stop()

image = load_image(uploaded_file)
width, height = image.size

st.subheader(uploaded_file.name)
st.caption(f"{width} × {height} pixels")
st.image(image)