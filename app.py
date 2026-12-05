"""Plot Digitizer: extract x-y data from an image of a graph."""
 
import csv
import io
from pathlib import Path
 
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageEnhance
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
 
ZOOM_LEVELS = [1, 1.5, 2, 3, 4]
 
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
        # Text in the calibration boxes (text, so "1e5" can be typed):
        "x0": "0", "y0": "0", "x1": "10", "y1": "10",
        "x_label": "x", "y_label": "y",  # axis names for the CSV
        "import_message": None,          # result of the last CSV import
        "import_count": 0,               # gives the CSV box a fresh key each time
        "pan_x": 50, "pan_y": 50,  # position of the zoom window (0-100)
        "pan_request": None,       # a drag that should move the zoom window
    }
    for name, value in defaults.items():
        if name not in st.session_state:
            st.session_state[name] = value
    if not st.session_state.datasets:
        add_dataset()
 
 
def reset_calibration():
    """Forget the calibration clicks so the user can redo them."""
    st.session_state.calib_pixels = {}
 
 
def reset_datasets():
    """Remove all datasets and start again with one empty dataset."""
    st.session_state.datasets = []
    st.session_state.next_id = 1
    add_dataset()
 
 
def forget_calibration_point(name):
    """Remove one calibration click so the user can click it again.
 
    ``next_calibration_step`` always asks for the first missing point,
    so the next click on the image replaces exactly this one.
    """
    st.session_state.calib_pixels.pop(name, None)
 
 
def start_over():
    """Clear the calibration and every dataset, keeping the same image."""
    reset_calibration()
    reset_datasets()
 
 
def use_log_friendly_origin(axis):
    """When a log axis is switched on, change an origin value of 0 to 1.
 
    log10(0) doesn't exist, and log plots usually start at 1 (or 0.1, 10...).
    """
    key = f"{axis}0"
    if st.session_state[f"log_{axis}"] and st.session_state[key].strip() in ("0", ""):
        st.session_state[key] = "1"
 
 
def parse_number(text):
    """Turn typed text like "25", "-3.5" or "1e5" into a float.
 
    Returns
    -------
    float or None
        The number, or None if the text isn't a valid number.
    """
    try:
        value = float(text)
    except ValueError:
        return None
    return value if np.isfinite(value) else None
 
 
def add_dataset(name=None):
    """Create a new, empty dataset with the next colour and select it.
 
    Parameters
    ----------
    name : str, optional
        The dataset's name. If not given, it is called "Dataset <number>".
    """
    new_id = st.session_state.next_id
    st.session_state.next_id += 1
    st.session_state.datasets.append({
        "id": new_id,
        "name": name or f"Dataset {new_id}",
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
    names = {"x0": "Origin x", "y0": "Origin y",
             "x1": "x at the X tick", "y1": "y at the Y tick"}
    for key, value in axis_values.items():
        if value is None:
            return f"“{names[key]}” isn't a number. Type something like 10, 0.5 or 1e5."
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
 
 
def zoom_view(image_size, zoom, pan_x, pan_y):
    """Work out which part of the image to show when zoomed in.
 
    Parameters
    ----------
    image_size : tuple of int
        The full image's (width, height).
    zoom : float
        1 shows the whole image, 2 shows half the width and height, etc.
    pan_x, pan_y : float
        0 to 100: where the visible window sits (0 = left/top edge,
        100 = right/bottom edge).
 
    Returns
    -------
    tuple of float
        (left, top, width, height) of the visible window, in image pixels.
    """
    width, height = image_size
    view_w, view_h = width / zoom, height / zoom
    left = (width - view_w) * pan_x / 100
    top = (height - view_h) * pan_y / 100
    return left, top, view_w, view_h
 
 
def draw_markers(image, view, calib_pixels, datasets):
    """Crop the image to the zoom window and draw all the markers on it.
 
    The cropped part is enlarged back to the full image size, so zooming
    makes the plot bigger while the markers stay a comfortable size.
 
    Parameters
    ----------
    image : PIL.Image.Image
        The full uploaded image.
    view : tuple of float
        (left, top, width, height) from ``zoom_view``.
    calib_pixels : dict
        Calibration clicks, in full-image pixels.
    datasets : list of dict
        The datasets, with points in full-image pixels.
 
    Returns
    -------
    PIL.Image.Image
        The picture to show on screen.
    """
    left, top, view_w, view_h = view
    shown = image.crop((left, top, left + view_w, top + view_h))
    shown = shown.resize(image.size, Image.Resampling.LANCZOS)
    scale = image.width / view_w
 
    def on_screen(px, py):
        """Convert a full-image pixel into a pixel on the zoomed picture."""
        return (px - left) * scale, (py - top) * scale
 
    draw = ImageDraw.Draw(shown)
    size = max(6, min(image.size) // 60)  # marker size scales with the image
 
    for step, point in calib_pixels.items():
        px, py = on_screen(*point)
        # A crosshair: one horizontal and one vertical line through the click.
        draw.line([(px - size, py), (px + size, py)], fill=CALIBRATION_COLOR, width=2)
        draw.line([(px, py - size), (px, py + size)], fill=CALIBRATION_COLOR, width=2)
        draw.text((px + size + 2, py - 2 * size), CALIBRATION_LABELS[step],
                  fill=CALIBRATION_COLOR, font_size=2 * size)
 
    r = max(4, size * 2 // 3)  # radius of each data point
    for dataset in datasets:
        for point in dataset["points"]:
            px, py = on_screen(*point)
            # A black ring around a coloured centre stands out on any plot.
            draw.ellipse([(px - r, py - r), (px + r, py + r)],
                         fill=dataset["color"], outline="black", width=2)
    return shown
 
 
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
 
 
def parse_csv_datasets(text):
    """Read a CSV laid out like this app's export (two columns per dataset).
 
    Also accepts simpler files: a single header row of axis names, or no
    header at all, as long as the numbers come in x, y column pairs.
 
    Parameters
    ----------
    text : str
        The contents of the CSV file.
 
    Returns
    -------
    tuple
        (names, x_label, y_label, columns) where ``names`` has one name per
        dataset (or None) and ``columns`` is a list of [(x, y), ...] lists.
 
    Raises
    ------
    ValueError
        If the file doesn't contain x, y number pairs.
    """
    rows = [row for row in csv.reader(io.StringIO(text)) if any(c.strip() for c in row)]
 
    def is_number_row(row):
        """True if every non-empty cell in the row is a number."""
        cells = [c.strip() for c in row if c.strip()]
        return bool(cells) and all(parse_number(c) is not None for c in cells)
 
    # Header rows are the ones before the first row of numbers.
    first_data = next((i for i, row in enumerate(rows) if is_number_row(row)), None)
    if first_data is None:
        raise ValueError("I couldn't find any numbers in that file.")
    headers, data = rows[:first_data], rows[first_data:]
 
    width = max(len(row) for row in data)
    if width < 2:
        raise ValueError("Each dataset needs two columns: x and y.")
    n_datasets = width // 2
 
    names = [None] * n_datasets
    x_label = y_label = None
    if len(headers) >= 2:      # app format: names row, then axis-labels row
        names = [headers[0][2 * j].strip() if 2 * j < len(headers[0]) else None
                 for j in range(n_datasets)]
    if headers:                # the last header row holds the axis labels
        labels = headers[-1]
        x_label = labels[0].strip() if len(labels) > 0 else None
        y_label = labels[1].strip() if len(labels) > 1 else None
 
    columns = []
    for j in range(n_datasets):
        points = []
        for row in data:
            cells = row[2 * j:2 * j + 2]
            if len(cells) == 2:
                x, y = parse_number(cells[0]), parse_number(cells[1])
                if x is not None and y is not None:
                    points.append((x, y))
        columns.append(points)
    return names, x_label, y_label, columns
 
 
def import_csv(key):
    """Add the datasets from the uploaded CSV file to the image.
 
    Runs as a callback (before the script reruns), so it reads everything
    it needs straight from ``st.session_state``.
 
    Parameters
    ----------
    key : str
        The key of the file-upload box the CSV came from.
    """
    state = st.session_state
    uploaded = state[key]
    if uploaded is None:
        return
    # Changing the key empties the upload box, so the same file can be
    # uploaded again later and isn't imported twice by accident.
    state.import_count += 1
    axis_values = {k: parse_number(state[k]) for k in ("x0", "y0", "x1", "y1")}
    log_x, log_y = state.get("log_x", False), state.get("log_y", False)
    if next_calibration_step() is not None or calibration_problem(
            state.calib_pixels, axis_values, log_x, log_y):
        state.import_message = ("error", "Calibrate the axes first, so the app "
                                         "knows where the numbers go on the image.")
        return
 
    try:
        text = uploaded.getvalue().decode("utf-8-sig")  # -sig skips Excel's BOM
        names, x_label, y_label, columns = parse_csv_datasets(text)
    except (ValueError, UnicodeDecodeError) as error:
        state.import_message = ("error", f"Couldn't read that CSV: {error}")
        return
 
    # A brand-new, still-empty "Dataset 1" isn't worth keeping.
    if len(state.datasets) == 1 and not state.datasets[0]["points"]:
        state.datasets = []
 
    added = skipped = 0
    for name, points in zip(names, columns):
        add_dataset(name)
        dataset = state.datasets[-1]
        for x, y in points:
            if (log_x and x <= 0) or (log_y and y <= 0):
                skipped += 1  # can't place 0 or negatives on a log axis
                continue
            dataset["points"].append(
                data_to_pixel(x, y, state.calib_pixels, axis_values, log_x, log_y))
            added += 1
    if not state.datasets:
        add_dataset()
    if x_label:
        state.x_label = x_label
    if y_label:
        state.y_label = y_label
 
    message = f"Imported {added} points in {len(columns)} dataset(s)."
    if skipped:
        message += f" Skipped {skipped} that can't go on a log axis."
    state.import_message = ("success", message)
 
 
def show_how_to_use():
    """Draw the "How to use" guide (one fold-out section per topic)."""
    with st.expander("🚀 Basic setup", expanded=True):
        st.markdown(
            "1. **Upload** a picture of a graph in the *Image* tab.\n"
            "2. **Calibrate:** click 3 spots on the image when asked: the "
            "**origin** (O), a labelled tick on the **x-axis** (X) and a "
            "labelled tick on the **y-axis** (Y).\n"
            "3. In the *Calibrate* panel, **type the number printed** at each "
            "of those spots.\n"
            "4. **Digitize:** click along a line. Use **＋ New** for each "
            "extra line.\n"
            "5. **Export:** name the axes and press **Download CSV**."
        )
        st.caption("Pick X and Y ticks far from the origin: the further "
                   "apart, the more accurate the results.")
 
    with st.expander("📈 Log and semi-log graphs"):
        st.markdown(
            "On a **log axis** the labels jump by multiples, like "
            "1, 10, 100, 1000 (often written 10⁰, 10¹, 10², 10³).\n\n"
            "1. Tick **Log x-axis** and/or **Log y-axis**, whichever axis "
            "has those jumps. A *semi-log* graph has only one.\n"
            "2. Type the **number printed at the tick you click**, not its "
            "position. If you click the tick labelled **10⁵**, type "
            "**1e5** (or 100000), not 5 or 10.\n"
            "3. A log axis can't contain **0 or negatives**, since log(0) "
            "doesn't exist. Its origin is usually **1** (or 0.1, 0.01…).\n\n"
            "**Example:** y-axis from 10⁰ to 10⁵. Origin y = **1**, "
            "Y tick (top label) = **1e5**, and tick Log y-axis."
        )
        st.caption("Shortcut: 1e3 = 1000, 1e-2 = 0.01, 2.5e4 = 25000.")
 
    with st.expander("🔍 Zoom and moving around"):
        st.markdown(
            "- Pick **1.5× to 4×** above the image for precise clicks.\n"
            "- **Drag the image** (hold the left button) to move around while "
            "zoomed, or use the ↔ / ↕ sliders.\n"
            "- Use the **left** mouse button only: a right-click also "
            "counts as a click."
        )
 
    with st.expander("🩹 Fixing mistakes"):
        st.markdown(
            "- **Wrong calibration click:** press ↺ next to that point "
            "and click it again. Your data points update automatically.\n"
            "- **Wrong data point:** **↶ Undo**, or edit/delete its row in "
            "the table under the image.\n"
            "- **Wrong values?** Check the numbers typed in the Calibrate "
            "panel and the Log boxes first.\n"
            "- **Start over** clears everything for the current image."
        )
 
    with st.expander("📂 CSV files"):
        st.markdown(
            "- **Export:** row 1 holds dataset names, row 2 axis names, then "
            "x, y pairs (two columns per dataset).\n"
            "- **Import:** calibrate first, then use *Import points from a "
            "CSV* in the Datasets panel to put a saved file back on the image."
        )
 
 
def progress_bar_html(done_flags):
    """Build the HTML for the "1 Upload > 2 Calibrate > ..." progress bar.
 
    Parameters
    ----------
    done_flags : list of bool
        Whether each of the four steps is finished.
 
    Returns
    -------
    str
        HTML: finished steps get a tick, the current step is highlighted.
    """
    names = ["Upload", "Calibrate", "Digitize", "Export"]
    current = done_flags.index(False) if False in done_flags else len(names)
    parts = []
    for number, (name, done) in enumerate(zip(names, done_flags), start=1):
        if done:
            style = "background:#16a34a; color:white;"
            label = f"✓ {name}"
        elif number - 1 == current:
            style = "background:#2563eb; color:white;"
            label = f"{number} · {name}"
        else:
            style = "border:1px solid rgba(128,128,128,0.5); opacity:0.6;"
            label = f"{number} · {name}"
        parts.append(f"<span style='{style} padding:4px 14px; border-radius:999px; "
                     f"font-weight:600; font-size:0.9em; white-space:nowrap'>{label}</span>")
    arrow = "<span style='opacity:0.4; margin:0 6px'>›</span>"
    return ("<div style='display:flex; flex-wrap:wrap; align-items:center; gap:4px; "
            "margin-bottom:0.5rem'>" + arrow.join(parts) + "</div>")
 
 
# ---------- Setup ----------
init_state()
 
# ---------- Sidebar: Step 1 (upload) ----------
st.sidebar.title("📈 Plot Digitizer")
st.sidebar.caption("Turn a picture of a graph back into numbers.")
image_tab, help_tab = st.sidebar.tabs(["🖼️ Image", "📖 How to use"])
 
with help_tab:
    show_how_to_use()
 
uploaded_file = image_tab.file_uploader(
    "**Upload an image of a graph**",
    type=["png", "jpg", "jpeg", "gif", "tif", "tiff"],
)
 
if uploaded_file is None:
    # Welcome screen: explain the whole process before anything else.
    st.title("📈 Plot Digitizer")
    st.markdown("Extract the **x-y data** from an image of a graph, such as a "
                "scanned textbook figure or a screenshot from a paper, and "
                "download it as a CSV file.")
    st.info("👈 **Start by uploading an image** (PNG, JPG, GIF or TIFF) "
            "in the sidebar.")
 
    st.subheader("How it works")
    steps = [
        ("1️⃣ Upload", "Any PNG, JPG, GIF or TIFF image, in colour or greyscale."),
        ("2️⃣ Calibrate", "Click the origin, a tick on the x-axis and a tick on "
                         "the y-axis, then type their real values. Log axes and "
                         "slightly rotated scans are supported."),
        ("3️⃣ Digitize", "Click points along each line. Use a separate dataset "
                        "for each line; each one gets its own colour."),
        ("4️⃣ Export", "Name your axes, check the table and download a CSV."),
    ]
    for column, (title, text) in zip(st.columns(4), steps):
        with column.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)
    st.caption("💡 Tip: the **📖 How to use** tab in the sidebar explains "
               "each step, including log graphs.")
    st.stop()
 
# A different file means the old calibration and points no longer apply.
if uploaded_file.file_id != st.session_state.image_id:
    st.session_state.image_id = uploaded_file.file_id
    reset_calibration()
    reset_datasets()
 
image = load_image(uploaded_file)
 
# ---------- Work out where the user is ----------
step = next_calibration_step()
datasets = st.session_state.datasets
active = datasets[st.session_state.active]
total_points = sum(len(d["points"]) for d in datasets)
 
with image_tab:
    dim_image = st.toggle("🌙 Dim the image", help="Make bright white plots "
                          "easier on the eyes. Doesn't change your data.")
    st.button("↺ Start over with this image", use_container_width=True,
              on_click=start_over,
              help="Clear the calibration and all points")
    st.caption("New here? Open the **📖 How to use** tab above.")
 
# Two columns: the image on the left, the controls on the right.
left_col, right_col = st.columns([3, 2], gap="large")
 
# ---------- Right column: Calibration ----------
with right_col:
    with st.expander("**📐 Calibrate the axes**" + (" ✅" if step is None else ""),
                     expanded=step is not None):
        col_a, col_b = st.columns(2)
        log_x = col_a.checkbox("Log x-axis", key="log_x",
                               on_change=use_log_friendly_origin, args=("x",),
                               help="Tick if the x-axis goes 1, 10, 100, ...")
        log_y = col_b.checkbox("Log y-axis", key="log_y",
                               on_change=use_log_friendly_origin, args=("y",),
                               help="Tick if the y-axis goes 1, 10, 100, ...")
 
        st.caption("Type the real value at each spot you click "
                   "(scientific notation like 1e5 works):")
        if log_x or log_y:
            st.info("**Log axis:** type the number printed at the tick, e.g. "
                    "**1e5** for 10⁵, never 0. See 📖 *How to use*.", icon="📈")
        clicked = st.session_state.calib_pixels
 
        def status(name):
            """A tick if this calibration point has been clicked, else a hint."""
            if name in clicked:
                return "✅"
            return "👉" if name == step else "⬜"
 
        def redo_button(column, name):
            """A small ↺ button that forgets just this one calibration click."""
            column.button("↺", key=f"redo_{name}", use_container_width=True, on_click=forget_calibration_point,
                          args=(name,), disabled=name not in clicked,
                          help="Redo just this click")
 
        row = st.columns([4, 4, 4, 3], vertical_alignment="bottom")
        row[0].markdown(f"{status('origin')} **O** origin")
        x0_text = row[1].text_input("x value", key="x0")
        y0_text = row[2].text_input("y value", key="y0")
        redo_button(row[3], "origin")
        row = st.columns([4, 4, 4, 3], vertical_alignment="bottom")
        row[0].markdown(f"{status('x_axis')} **X** x-axis")
        x1_text = row[1].text_input("x value", key="x1")
        redo_button(row[3], "x_axis")
        row = st.columns([4, 4, 4, 3], vertical_alignment="bottom")
        row[0].markdown(f"{status('y_axis')} **Y** y-axis")
        y1_text = row[2].text_input("y value", key="y1")
        redo_button(row[3], "y_axis")
 
        st.button("↺ Redo all 3 calibration clicks", on_click=reset_calibration,
                  use_container_width=True)
 
axis_values = {"x0": parse_number(x0_text), "y0": parse_number(y0_text),
               "x1": parse_number(x1_text), "y1": parse_number(y1_text)}
problem = None
if step is None:
    problem = calibration_problem(st.session_state.calib_pixels, axis_values,
                                  log_x, log_y)
calibrated = step is None and problem is None
 
# ---------- Right column: Datasets ----------
with right_col:
    with st.container(border=True):
        st.markdown("**✏️ Datasets** — one per line on the graph")
        choice = st.selectbox(
            "Clicks are added to",
            options=list(range(len(datasets))),
            index=st.session_state.active,
            format_func=lambda i: f"{datasets[i]['name']}  ({len(datasets[i]['points'])} points)",
        )
        st.session_state.active = int(choice)
        active = datasets[st.session_state.active]
        st.text_input(
            "Name",
            value=active["name"],
            key=f"name_{active['id']}",
            on_change=rename_dataset,
            args=(st.session_state.active,),
        )
        col_a, col_b, col_c = st.columns(3)
        col_a.button("＋ New", on_click=add_dataset, use_container_width=True,
                     help="Start a new dataset (a new line on the graph)")
        col_b.button("↶ Undo", on_click=undo_point, use_container_width=True,
                     disabled=not active["points"],
                     help="Remove the last point you clicked in this dataset")
        col_c.button("🗑", on_click=delete_dataset, use_container_width=True,
                     help="Delete this whole dataset")
 
        with st.expander("📂 Import points from a CSV"):
            st.caption("Load a CSV (for example one exported by this app) and "
                       "show its points on this image. Calibrate first.")
            upload_key = f"csv_import_{st.session_state.import_count}"
            st.file_uploader("CSV file", type=["csv"], key=upload_key,
                             on_change=import_csv, args=(upload_key,),
                             label_visibility="collapsed")
        if st.session_state.import_message:
            kind, text = st.session_state.import_message
            (st.success if kind == "success" else st.error)(text)
            st.session_state.import_message = None  # show it only once
 
# ---------- Right column: Export ----------
filled = [d for d in datasets if d["points"]]
csv_text = None
with right_col:
    with st.container(border=True):
        st.markdown("**💾 Export**")
        col_a, col_b = st.columns(2)
        x_label = col_a.text_input("X-axis name", key="x_label").strip() or "x"
        y_label = col_b.text_input("Y-axis name", key="y_label").strip() or "y"
        if calibrated and filled:
            csv_text = build_csv(filled, st.session_state.calib_pixels, axis_values,
                                 log_x, log_y, x_label, y_label)
            st.download_button(
                f"⬇ Download CSV  ({len(filled)} dataset{'s' if len(filled) > 1 else ''})",
                data=csv_text,
                file_name=f"{Path(uploaded_file.name).stem}_data.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )
        else:
            st.button("⬇ Download CSV", disabled=True, use_container_width=True,
                      help="Calibrate the axes and click some points first.")
 
# ---------- Left column: progress, instructions and the image ----------
with left_col:
    st.markdown(progress_bar_html([True, calibrated, total_points > 0,
                                   csv_text is not None]),
                unsafe_allow_html=True)
 
    if step is not None:
        number = CALIBRATION_STEPS.index(step) + 1
        st.info(f"**Calibration {number} of 3:** {CALIBRATION_PROMPTS[step]}", icon="🎯")
    elif problem:
        st.error(problem, icon="⚠️")
    else:
        st.success(f"Click points on the graph to add them to **{active['name']}**.",
                   icon="✅")
 
    col_zoom, col_x, col_y = st.columns([3, 2, 2], vertical_alignment="bottom")
    zoom = col_zoom.segmented_control("🔍 Zoom", options=ZOOM_LEVELS, default=1,
                                      format_func=lambda z: f"{z}×", key="zoom")
    zoom = zoom or 1  # clicking the selected button again un-selects it
    # A drag on the image (handled further down) asks to move the window.
    # Widget values can only be changed *before* the widget is drawn,
    # so we apply that request here, just before the sliders.
    if st.session_state.pan_request is not None:
        st.session_state.pan_x, st.session_state.pan_y = st.session_state.pan_request
        st.session_state.pan_request = None
    pan_x = col_x.slider("↔ Left / right", 0, 100, key="pan_x", disabled=zoom == 1)
    pan_y = col_y.slider("↕ Up / down", 0, 100, key="pan_y", disabled=zoom == 1)
    view = zoom_view(image.size, zoom, pan_x, pan_y)
 
    shown_image = draw_markers(image, view, st.session_state.calib_pixels, datasets)
    if dim_image:
        shown_image = ImageEnhance.Brightness(shown_image).enhance(0.7)
    # click_and_drag=True reports where the mouse went down (x1, y1) and
    # where it came back up (x2, y2), so we can tell clicks from drags.
    click = streamlit_image_coordinates(shown_image, key="plot", use_column_width=True,
                                        cursor="crosshair", click_and_drag=True)
    if zoom > 1:
        st.caption("💡 Drag the image to move around while zoomed in.")
    st.caption(f"{uploaded_file.name} · {image.width} × {image.height} pixels")
 
# The component keeps returning the *last* click on every rerun,
# so we only act when it's a click we haven't handled yet.
if click is not None and click != st.session_state.last_click:
    st.session_state.last_click = click
    left, top, view_w, view_h = view
    # How far the mouse moved between pressing and releasing (screen pixels).
    drag_x = click["x2"] - click["x1"]
    drag_y = click["y2"] - click["y1"]
 
    if abs(drag_x) > 5 or abs(drag_y) > 5:
        # A drag: move the zoom window the opposite way, like dragging a map.
        if zoom > 1:
            move_x = -drag_x * view_w / click["width"]    # in image pixels
            move_y = -drag_y * view_h / click["height"]
            new_left = min(max(left + move_x, 0), image.width - view_w)
            new_top = min(max(top + move_y, 0), image.height - view_h)
            st.session_state.pan_request = (
                round(100 * new_left / (image.width - view_w)),
                round(100 * new_top / (image.height - view_h)),
            )
            st.rerun()
    else:
        # A click: undo the screen shrinking and the zoom to get image pixels.
        point = (left + click["x1"] * view_w / click["width"],
                 top + click["y1"] * view_h / click["height"])
        if step is not None:
            st.session_state.calib_pixels[step] = point
            st.rerun()  # run again right away so the new marker appears
        elif calibrated:
            active["points"].append(point)
            active["version"] += 1
            st.rerun()
 
# ---------- Left column: legend and the editable table ----------
if calibrated:
    with left_col:
        legend = "  ·  ".join(
            f"<span style='color:{d['color']}; font-size:1.3em'>●</span> "
            f"{d['name']} ({len(d['points'])})"
            for d in datasets
        )
        st.markdown(legend, unsafe_allow_html=True)
 
        st.markdown(f"#### Points in <span style='color:{active['color']}'>●</span> "
                    f"{active['name']}", unsafe_allow_html=True)
        st.caption("Double-click a number to edit it and the dot moves. Select a row "
                   "and press Delete to remove it, or type in the last row to add one.")
 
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
        bad_log = ((log_x and (edited["x"] <= 0).any())
                   or (log_y and (edited["y"] <= 0).any()))
 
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
 
    if csv_text:
        with right_col:
            with st.expander("👀 Preview the CSV file"):
                st.code(csv_text, language=None)
 