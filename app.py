"""Plot Digitizer: extract x-y data from an image of a graph."""

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")

# The three calibration points, in the order the user clicks them.
CALIBRATION_STEPS = ["origin", "x_axis", "y_axis"]
CALIBRATION_PROMPTS = {
    "origin": "Click the **origin** (where the x and y axes meet).",
    "x_axis": "Click a labelled tick on the **x-axis**, far from the origin.",
    "y_axis": "Click a labelled tick on the **y-axis**, far from the origin.",
}
CALIBRATION_LABELS = {"origin": "O", "x_axis": "X", "y_axis": "Y"}
CALIBRATION_COLOR = (220, 20, 60)  # crimson red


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


def init_state():
    """Create the session_state entries the app needs, if they don't exist yet."""
    defaults = {
        "image_id": None,      # which uploaded file we're working on
        "calib_pixels": {},    # e.g. {"origin": (102.0, 410.5), ...}
        "last_click": None,    # the last click we already handled
        "test_point": None,    # a click made after calibration, for checking
    }
    for name, value in defaults.items():
        if name not in st.session_state:
            st.session_state[name] = value


def reset_calibration():
    """Forget the calibration clicks so the user can redo them."""
    st.session_state.calib_pixels = {}
    st.session_state.test_point = None


def next_calibration_step():
    """Return the next calibration point to click, or None if all are done."""
    for step in CALIBRATION_STEPS:
        if step not in st.session_state.calib_pixels:
            return step
    return None


def to_data_value(start, end, fraction, is_log):
    """Find the value that is ``fraction`` of the way from ``start`` to ``end``.

    Parameters
    ----------
    start, end : float
        The axis values at the origin and at the calibration tick.
    fraction : float
        How far along the axis the point is (0 = origin, 1 = the tick).
    is_log : bool
        True if the axis is logarithmic.

    Returns
    -------
    float
        The axis value at that position.
    """
    if is_log:
        # On a log axis, equal distances mean equal *ratios*,
        # so we interpolate the exponents (log10 values) instead.
        log_value = np.log10(start) + fraction * (np.log10(end) - np.log10(start))
        return 10 ** log_value
    return start + fraction * (end - start)


def pixel_to_data(point, calib_pixels, axis_values, log_x, log_y):
    """Convert a clicked pixel position into graph (x, y) values.

    The arrows origin->X and origin->Y describe the graph's axes, even
    when the scan is rotated. We write the click as
    ``origin + a * (origin->X) + b * (origin->Y)`` and solve for a and b.

    Parameters
    ----------
    point : tuple of float
        The clicked pixel position (column, row).
    calib_pixels : dict
        Pixel positions of the "origin", "x_axis" and "y_axis" clicks.
    axis_values : dict
        The real values typed by the user: "x0", "y0" (origin),
        "x1" (x-axis tick) and "y1" (y-axis tick).
    log_x, log_y : bool
        Whether each axis is logarithmic.

    Returns
    -------
    tuple of float
        The (x, y) value of the point on the graph.
    """
    origin = np.array(calib_pixels["origin"])
    x_arrow = np.array(calib_pixels["x_axis"]) - origin
    y_arrow = np.array(calib_pixels["y_axis"]) - origin

    # Solve the 2x2 system  [x_arrow  y_arrow] @ [a, b] = point - origin
    matrix = np.column_stack([x_arrow, y_arrow])
    a, b = np.linalg.solve(matrix, np.array(point) - origin)

    x = to_data_value(axis_values["x0"], axis_values["x1"], a, log_x)
    y = to_data_value(axis_values["y0"], axis_values["y1"], b, log_y)
    return float(x), float(y)


def calibration_problem(calib_pixels, axis_values, log_x, log_y):
    """Check the calibration and describe the first problem found.

    Returns
    -------
    str or None
        A message explaining what is wrong, or None if everything is OK.
    """
    if axis_values["x0"] == axis_values["x1"]:
        return "The origin and x-axis tick need different x values."
    if axis_values["y0"] == axis_values["y1"]:
        return "The origin and y-axis tick need different y values."
    if log_x and min(axis_values["x0"], axis_values["x1"]) <= 0:
        return "A log x-axis can't contain 0 or negative values."
    if log_y and min(axis_values["y0"], axis_values["y1"]) <= 0:
        return "A log y-axis can't contain 0 or negative values."

    origin = np.array(calib_pixels["origin"])
    x_arrow = np.array(calib_pixels["x_axis"]) - origin
    y_arrow = np.array(calib_pixels["y_axis"]) - origin
    # The determinant is ~0 when the three clicks lie on one straight line.
    area = abs(np.linalg.det(np.column_stack([x_arrow, y_arrow])))
    if area < 1e-3 * np.linalg.norm(x_arrow) * np.linalg.norm(y_arrow) + 1e-9:
        return "The three calibration clicks are in a straight line. Please redo them."
    return None


def draw_markers(image, calib_pixels, test_point):
    """Return a copy of the image with the calibration points drawn on it."""
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    size = max(6, min(image.size) // 60)  # marker size scales with the image

    for step, (px, py) in calib_pixels.items():
        # A crosshair: one horizontal and one vertical line through the click.
        draw.line([(px - size, py), (px + size, py)], fill=CALIBRATION_COLOR, width=2)
        draw.line([(px, py - size), (px, py + size)], fill=CALIBRATION_COLOR, width=2)
        draw.text((px + size + 2, py - 2 * size), CALIBRATION_LABELS[step],
                  fill=CALIBRATION_COLOR, font_size=2 * size)

    if test_point is not None:
        px, py = test_point
        r = size // 2
        draw.ellipse([(px - r, py - r), (px + r, py + r)], outline="black",
                     fill=(30, 144, 255), width=1)
    return marked


# ---------- Setup ----------
init_state()

# ---------- Sidebar: Step 1 (upload) ----------
st.sidebar.title("📈 Plot Digitizer")
st.sidebar.markdown("**Step 1:** Upload an image of a graph")

uploaded_file = st.sidebar.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg", "gif", "tif", "tiff"],
)

if uploaded_file is None:
    st.title("Plot Digitizer")
    st.info("👈 Start by uploading an image of a graph in the sidebar.")
    st.stop()

# A different file means the old calibration no longer applies.
if uploaded_file.file_id != st.session_state.image_id:
    st.session_state.image_id = uploaded_file.file_id
    reset_calibration()

image = load_image(uploaded_file)

# ---------- Sidebar: Step 2 (calibrate) ----------
st.sidebar.divider()
st.sidebar.markdown("**Step 2:** Calibrate the axes")

col_a, col_b = st.sidebar.columns(2)
log_x = col_a.checkbox("Log x-axis")
log_y = col_b.checkbox("Log y-axis")

st.sidebar.caption("Type the real values at the points you click:")
col_a, col_b = st.sidebar.columns(2)
axis_values = {
    "x0": col_a.number_input("Origin x", value=1.0 if log_x else 0.0, format="%g"),
    "y0": col_b.number_input("Origin y", value=1.0 if log_y else 0.0, format="%g"),
    "x1": col_a.number_input("X-axis tick x", value=10.0, format="%g"),
    "y1": col_b.number_input("Y-axis tick y", value=10.0, format="%g"),
}

st.sidebar.button("↺ Redo calibration clicks", on_click=reset_calibration)

# ---------- Main area ----------
step = next_calibration_step()
if step is not None:
    number = CALIBRATION_STEPS.index(step) + 1
    st.info(f"**Calibration {number}/3:** {CALIBRATION_PROMPTS[step]}")
else:
    problem = calibration_problem(st.session_state.calib_pixels, axis_values, log_x, log_y)
    if problem:
        st.error(problem)
    else:
        st.success("✅ Calibrated! Click anywhere on the graph to check a value.")

marked_image = draw_markers(image, st.session_state.calib_pixels,
                            st.session_state.test_point)
click = streamlit_image_coordinates(marked_image, key="plot", width="content",
                                    cursor="crosshair")

# The component keeps returning the *last* click on every rerun,
# so we only act when it's a click we haven't handled yet.
if click is not None and click != st.session_state.last_click:
    st.session_state.last_click = click
    # The image may be shown smaller than its real size: scale back up.
    scale = image.width / click["width"]
    point = (click["x"] * scale, click["y"] * scale)

    if step is not None:
        st.session_state.calib_pixels[step] = point
    else:
        st.session_state.test_point = point
    st.rerun()  # run again right away so the new marker appears

if step is None and st.session_state.test_point is not None and not problem:
    x, y = pixel_to_data(st.session_state.test_point, st.session_state.calib_pixels,
                         axis_values, log_x, log_y)
    st.metric("Value at the blue dot", f"x = {x:.4g},  y = {y:.4g}")
