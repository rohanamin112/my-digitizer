"""Plot Digitizer: extract x-y data from an image of a graph."""
 
import csv
import io
 
import numpy as np
import pandas as pd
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
 
# One colour per dataset (hex codes). Dataset 1 gets the first, and so on.
DATASET_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f",
]
 
 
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
        "datasets": [],        # list of dicts: {"id", "name", "color", "points"}
        "next_id": 1,          # id for the next dataset we create
        "active": 0,           # index of the dataset that clicks go into
    }
    for name, value in defaults.items():
        if name not in st.session_state:
            st.session_state[name] = value
    if not st.session_state.datasets:
        add_dataset()
 
 
def reset_calibration():
    """Forget the calibration clicks so the user can redo them."""
    st.session_state.calib_pixels = {}
 
 
def add_dataset():
    """Create a new, empty dataset with the next colour and select it."""
    new_id = st.session_state.next_id
    st.session_state.next_id += 1
    st.session_state.datasets.append({
        "id": new_id,
        "name": f"Dataset {new_id}",
        "color": DATASET_COLORS[(new_id - 1) % len(DATASET_COLORS)],
        "points": [],  # pixel positions (column, row) of each click
        "version": 0,  # goes up by 1 every time the points change
    })
    st.session_state.active = len(st.session_state.datasets) - 1
 
 
def undo_point():
    """Remove the most recent point from the active dataset."""
    points = st.session_state.datasets[st.session_state.active]["points"]
    if points:
        points.pop()
        st.session_state.datasets[st.session_state.active]["version"] += 1
 
 
def delete_dataset():
    """Delete the active dataset (always keeping at least one dataset)."""
    st.session_state.datasets.pop(st.session_state.active)
    if not st.session_state.datasets:
        add_dataset()
    st.session_state.active = max(0, st.session_state.active - 1)
 
 
def rename_dataset(index):
    """Copy the text box's contents into the dataset's name."""
    dataset = st.session_state.datasets[index]
    new_name = st.session_state[f"name_{dataset['id']}"].strip()
    if new_name:
        dataset["name"] = new_name
 
 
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
 
 
def to_fraction(start, end, value, is_log):
    """Do the opposite of ``to_data_value``: how far along the axis is ``value``?
 
    Returns
    -------
    float
        0 at the origin's value, 1 at the tick's value.
    """
    if is_log:
        return (np.log10(value) - np.log10(start)) / (np.log10(end) - np.log10(start))
    return (value - start) / (end - start)
 
 
def data_to_pixel(x, y, calib_pixels, axis_values, log_x, log_y):
    """Convert graph (x, y) values back into a pixel position on the image.
 
    This is ``pixel_to_data`` run backwards: find how far along each axis
    the values are (a and b), then walk that far along the axis arrows.
 
    Returns
    -------
    tuple of float
        The pixel position (column, row).
    """
    origin = np.array(calib_pixels["origin"])
    x_arrow = np.array(calib_pixels["x_axis"]) - origin
    y_arrow = np.array(calib_pixels["y_axis"]) - origin
    a = to_fraction(axis_values["x0"], axis_values["x1"], x, log_x)
    b = to_fraction(axis_values["y0"], axis_values["y1"], y, log_y)
    px, py = origin + a * x_arrow + b * y_arrow
    return float(px), float(py)
 
 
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
 
 
def draw_markers(image, calib_pixels, datasets):
    """Return a copy of the image with calibration and data points drawn on it."""
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    size = max(6, min(image.size) // 60)  # marker size scales with the image
 
    for step, (px, py) in calib_pixels.items():
        # A crosshair: one horizontal and one vertical line through the click.
        draw.line([(px - size, py), (px + size, py)], fill=CALIBRATION_COLOR, width=2)
        draw.line([(px, py - size), (px, py + size)], fill=CALIBRATION_COLOR, width=2)
        draw.text((px + size + 2, py - 2 * size), CALIBRATION_LABELS[step],
                  fill=CALIBRATION_COLOR, font_size=2 * size)
 
    r = max(4, size * 2 // 3)  # radius of each data point
    for dataset in datasets:
        for px, py in dataset["points"]:
            # A black ring around a coloured centre stands out on any plot.
            draw.ellipse([(px - r, py - r), (px + r, py + r)],
                         fill=dataset["color"], outline="black", width=2)
    return marked
 
 
def build_csv(datasets, calib_pixels, axis_values, log_x, log_y, x_label, y_label):
    """Build the CSV text in the layout the handout asks for.
 
    Row 1 has each dataset's name, row 2 has the axis labels, and the
    remaining rows hold the x, y values. Each dataset uses two columns.
 
    Parameters
    ----------
    datasets : list of dict
        The datasets, each with a "name" and a list of pixel "points".
    calib_pixels, axis_values, log_x, log_y
        The calibration, passed on to ``pixel_to_data``.
    x_label, y_label : str
        The names of the x and y axes.
 
    Returns
    -------
    str
        The contents of the CSV file.
    """
    # Convert every dataset's pixel clicks into (x, y) values.
    columns = []
    for dataset in datasets:
        values = [pixel_to_data(p, calib_pixels, axis_values, log_x, log_y)
                  for p in dataset["points"]]
        columns.append(values)
 
    rows = []
    name_row = []
    label_row = []
    for dataset in datasets:
        name_row += [dataset["name"], ""]   # the name sits above the x column
        label_row += [x_label, y_label]
    rows.append(name_row)
    rows.append(label_row)
 
    # Datasets can have different numbers of points: the longest one
    # decides how many rows we need, and shorter ones get blank cells.
    longest = max(len(values) for values in columns)
    for i in range(longest):
        row = []
        for values in columns:
            if i < len(values):
                x, y = values[i]
                row += [f"{x:.6g}", f"{y:.6g}"]
            else:
                row += ["", ""]
        rows.append(row)
 
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows(rows)
    return text.getvalue()
 
 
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
 
step = next_calibration_step()
problem = None
if step is None:
    problem = calibration_problem(st.session_state.calib_pixels, axis_values,
                                  log_x, log_y)
calibrated = step is None and problem is None
 
# ---------- Sidebar: Step 3 (datasets) ----------
st.sidebar.divider()
st.sidebar.markdown("**Step 3:** Click the data points")
 
datasets = st.session_state.datasets
choice = st.sidebar.selectbox(
    "Adding points to",
    options=list(range(len(datasets))),
    index=st.session_state.active,
    format_func=lambda i: f"{datasets[i]['name']} ({len(datasets[i]['points'])} pts)",
)
st.session_state.active = int(choice)
active = datasets[st.session_state.active]
st.sidebar.text_input(
    "Dataset name",
    value=active["name"],
    key=f"name_{active['id']}",
    on_change=rename_dataset,
    args=(st.session_state.active,),
)
st.sidebar.button("＋ New dataset", on_click=add_dataset, use_container_width=True,
                  help="Start a new dataset (a new line on the graph)")
col_a, col_b = st.sidebar.columns(2)
col_a.button("↶ Undo point", on_click=undo_point, use_container_width=True,
             help="Remove the last point you clicked in this dataset")
col_b.button("🗑 Delete", on_click=delete_dataset, use_container_width=True,
             help="Delete this whole dataset")
 
# ---------- Sidebar: Step 4 (export) ----------
st.sidebar.divider()
st.sidebar.markdown("**Step 4:** Name the axes and download")
x_label = st.sidebar.text_input("X-axis name", value="x").strip() or "x"
y_label = st.sidebar.text_input("Y-axis name", value="y").strip() or "y"
 
# Only datasets that have points go into the file.
filled = [d for d in datasets if d["points"]]
if calibrated and filled:
    csv_text = build_csv(filled, st.session_state.calib_pixels, axis_values,
                         log_x, log_y, x_label, y_label)
    st.sidebar.download_button(
        "⬇ Download CSV",
        data=csv_text,
        file_name="digitized_data.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )
else:
    st.sidebar.button("⬇ Download CSV", disabled=True, use_container_width=True,
                      help="Calibrate the axes and click some points first.")
 
# ---------- Main area ----------
if step is not None:
    number = CALIBRATION_STEPS.index(step) + 1
    st.info(f"**Calibration {number}/3:** {CALIBRATION_PROMPTS[step]}")
elif problem:
    st.error(problem)
else:
    st.success(f"✅ Calibrated! Click points on the graph to add them to "
               f"**{active['name']}**.")
 
marked_image = draw_markers(image, st.session_state.calib_pixels, datasets)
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
        st.rerun()  # run again right away so the new marker appears
    elif calibrated:
        active["points"].append(point)
        active["version"] += 1
        st.rerun()
 
# ---------- Points table (editable) ----------
if calibrated:
    st.markdown(f"#### Points in {active['name']}")
    st.caption("Edit a number to move its point. Select a row and press "
               "Delete to remove it, or add a row at the bottom.")
 
    values = [pixel_to_data(p, st.session_state.calib_pixels, axis_values,
                            log_x, log_y) for p in active["points"]]
    table = pd.DataFrame(values, columns=["x", "y"])
 
    edited = st.data_editor(
        table,
        num_rows="dynamic",  # lets the user add and delete rows
        hide_index=True,
        use_container_width=True,
        column_config={
            "x": st.column_config.NumberColumn(x_label, format="%.6g"),
            "y": st.column_config.NumberColumn(y_label, format="%.6g"),
        },
        # A new key whenever the points change makes the table start fresh.
        key=f"editor_{active['id']}_{active['version']}",
    )
 
    # Ignore rows that are completely empty (e.g. an extra row the user
    # added but never typed in), then only act once every remaining row is
    # filled in and something actually changed.
    edited = edited.dropna(how="all")
    complete = not edited.isna().any().any()
    changed = len(edited) != len(table) or not np.allclose(
        edited.to_numpy(dtype=float), table.to_numpy(dtype=float))
    bad_log = (log_x and (edited["x"] <= 0).any()) or (log_y and (edited["y"] <= 0).any())
 
    if complete and changed and bad_log:
        st.warning("Values on a log axis must be greater than 0.")
    elif complete and changed:
        active["points"] = [
            data_to_pixel(row.x, row.y, st.session_state.calib_pixels,
                          axis_values, log_x, log_y)
            for row in edited.itertuples()
        ]
        active["version"] += 1
        st.rerun()
 
    if filled:
        with st.expander("Preview the CSV file"):
            st.code(csv_text, language=None)
 