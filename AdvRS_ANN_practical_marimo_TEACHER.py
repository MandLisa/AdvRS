# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "numpy",
#     "pandas",
#     "scikit-learn",
#     "torch",
# ]
#
# [tool.marimo.runtime]
# auto_instantiate = true
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Build your own mini SNAP LAI processor (teacher version)")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Practical: build your own mini SNAP LAI processor
    ### Advanced Remote Sensing · Introduction to Deep Learning
    
    > 🔑 **Teacher version with solutions.** Do not share with students.

    In the lecture today, you learnt how a neural network is built step by step, starting from a simple linear regression.
    You also saw that ESA's **SNAP** software estimates leaf area index (LAI) from Sentinel-2 with exactly such a small neural network.
    Now it's your turn: you build a small version of this processor yourself, step by step.

    **After this practical you can**

    * explain how LAI is related to reflectance and NDVI,
    * show that a linear regression is the same as a single neuron,
    * train a small neural network and explain what its settings do,
    * (optional, Part 6) judge whether a model will also work in places it has never seen.

    | Part | What you do | How | Time |
    |---|---|---|---|
    | 0 | Your mission, setup and background (LAI, PROSAIL) | 👥 together | 15 min |
    | 1 | Look at the data | 👥 together | 7 min |
    | 2 | Linear regression: one band, then many bands | 👥 together, then 🧑‍💻 5 min on your own | 12 min |
    | 3 | The same regression as a single neuron | 👥 together, then 🧑‍💻 6 min on your own | 12 min |
    | 4 | A small neural network, and the SNAP architecture | 👥 short intro, then 🧑‍💻 6 + 9 min on your own | 20 min |
    | 5 | Overfitting | 🧑‍💻 6 min on your own | 9 min |
    | 6 (optional) | Random vs. spatial validation | 🧑‍💻 on your own, if you have time | 15 min |

    **How to work with this notebook**

    * This is a **marimo** notebook. It is *reactive*: when you change a setting, every result that depends on it updates by itself.
    * Each part starts with a green **▶ Run Part …** button. Nothing in that part runs before you click it. After that, the results update by themselves whenever you change a setting.
    * The practical switches between two modes. 👥 **Together**: we go through it step by step, so just follow along on your screen. 🧑‍💻 **Your turn**: you work on your own or with your neighbour for a fixed time. Then we compare results in a short 🔔 **check-in**. The guided parts get shorter as we go.
    * ✏️ marks a **task**: move a slider or pick an option, and watch what happens.
    * 💬 marks **questions**. Write your answers into the ✍️ cell right below. Click into the cell, replace *(your answer)* with your text, then click outside. marimo saves the notebook file automatically (press Ctrl/Cmd + S to be safe).
    * 🍪 **Hungry minds** at the very end collects extra questions. They are optional during the session and good for revising afterwards.
    * You don't need to write code. Most of the code is hidden. The few code cells you see are the core of each model: the regression, the learning loop and the network. Do read them. Curious about the rest? Hover over a cell and click the eye icon to show its code.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 0 · Your mission  ⏱ ~15 min (for all of Part 0)

    👥 **Together** · We go through Part 0 together. Just follow along on your screen.

    ### What does SNAP do?

    The **biophysical processor** in SNAP turns every Sentinel-2 pixel into an LAI value. Inside, it is a small feedforward neural network,
    exactly the kind of model from the lecture: one hidden layer with 5 neurons (tanh) and one linear output neuron for LAI.

    Its weights were learned from **simulated** data. A radiative transfer model (PROSAIL) produced the reflectance of many virtual canopies with known LAI.
    The network learned to go back from reflectance to LAI. Since then, it is applied to Sentinel-2 images all over the world.
    """)
    return


@app.cell(hide_code=True)
def _(flow, show):
    show(flow([
        ("PROSAIL", "simulate many canopies\nwith known LAI"),
        ("Sentinel-2 bands", "the reflectance the\nsatellite would see"),
        ("Neural network", "learns the way back:\nreflectance → LAI"),
        ("Every S2 pixel", "the trained network\nmakes an LAI map"),
    ], title="How the SNAP LAI processor was built, and how you will build yours"))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Your version

    You follow the same recipe: simulated Sentinel-2 reflectance from PROSAIL as input, LAI as output, and a small neural network in between.
    The idea is the same as in SNAP. Only a few things are simpler:

    * SNAP also uses the sun and viewing angles as inputs. Our data have one fixed geometry, so we leave them out.
    * SNAP was trained on a very large database of simulations. We use 1500 pixels from one simulated landscape.
    * In SNAP the network design is fixed. Here **you** decide how big it is and how it learns.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Setup

    First we load the Python packages and the data. The data are a CSV file with one row per pixel.

    * Click **▶ Load the data** below. If `lai_s2_landscape.csv` is in the same folder as this notebook, it is loaded from there.
    * Otherwise, use the upload button that appears below.
    """)
    return


@app.cell(hide_code=True)
def _():
    # Our toolbox for today. You don't need to know all of these by heart:
    import io  # lets us read an uploaded file from memory
    import os  # lets us check whether a file exists

    import marimo as mo  # the notebook itself (text, sliders, buttons)
    import matplotlib.pyplot as plt  # plots
    import numpy as np  # maths with arrays of numbers
    import pandas as pd  # tables (like a spreadsheet in Python)
    import torch  # PyTorch: the deep learning library
    from sklearn.linear_model import LinearRegression  # classic linear regression
    from sklearn.neighbors import NearestNeighbors  # finds the closest point (used in Part 6)
    from torch import nn  # nn = "neural network" building blocks

    # colours from the lecture slides, so everything looks the same
    DATA = "#1F6F8B"  # blue: the data (pixels)
    MODEL = "#50164A"  # purple: the model
    HIGHLIGHT = "#B8924A"  # gold: things to look at

    # make the plots a bit sharper and remove the box around them
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


    def show(fig):
        """Show a matplotlib figure in the notebook (and tidy up afterwards)."""
        out = mo.as_html(fig)
        plt.close(fig)  # close the figure, otherwise they pile up in memory
        return out


    def start_button(label):
        """A green button. Nothing in that part runs until you click it once."""
        return mo.ui.button(value=False, on_click=lambda _: True, label=f"▶ {label}", kind="success")


    # A marimo rule you will see everywhere: names that start with an underscore,
    #    like `_fig` or `_rmse`, only exist inside their own cell. That way, two cells
    #    can both have a `_fig` without getting in each other's way.
    return (
        DATA,
        HIGHLIGHT,
        LinearRegression,
        MODEL,
        NearestNeighbors,
        io,
        mo,
        nn,
        np,
        os,
        pd,
        plt,
        show,
        start_button,
        torch,
    )


@app.cell(hide_code=True)
def _(mo, os, start_button):
    FILE = "lai_s2_landscape.csv"
    upload = mo.ui.file(filetypes=[".csv"], label="Upload lai_s2_landscape.csv")
    load_button = start_button("Load the data")

    # show the upload button only if the file is NOT next to the notebook
    mo.vstack([load_button] if os.path.exists(FILE) else [load_button, upload])
    return FILE, load_button, upload


@app.cell(hide_code=True)
def _(FILE, io, load_button, mo, os, pd, upload):
    mo.stop(not load_button.value, mo.md("*Click **▶ Load the data** above.*"))

    # Plan A: the file is in the same folder. Plan B: someone uploaded it.
    if os.path.exists(FILE):
        df = pd.read_csv(FILE)
    elif upload.value:
        df = pd.read_csv(io.BytesIO(upload.contents()))
    else:
        df = None  # no data yet

    # no data → stop here politely, and all cells below wait patiently
    mo.stop(df is None, mo.md("⬆️ **Upload the CSV file above to start.**"))

    # `df` (short for "data frame") is our table: one row per pixel
    mo.vstack([mo.md(f"**{len(df)} pixels loaded.** Browse the table:"), df])
    return (df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What is in the table?**

    * `x`, `y`: position of the pixel in our study area (a grid of 120 × 120 pixels, 20 m each).
    * `B2` … `B12`: Sentinel-2 surface reflectance in 10 bands (B4 = red, B5 = red edge, B8 = NIR, B11 = SWIR, …).
    * `NDVI`: computed from B8 and B4.
    * `LAI`: the leaf area index we want to predict. Think of these values as field measurements for these 1500 pixels.
    """)
    return


@app.cell(hide_code=True)
def _(lai_sketch, mo, show):
    mo.vstack([
        mo.md(r"""
    ### Background 1 · What is LAI?

    **Leaf area index (LAI)** is the one-sided leaf area per unit ground area, in m² of leaves per m² of ground.
    LAI = 3 means that, if you stacked all leaves above one square metre of ground, they would cover it three times.
    Bare soil has an LAI of 0, a sparse meadow around 1, and a dense crop or forest often 5 or more.
    """),
        show(lai_sketch()),
        mo.md(r"""
    **Why do we care?** Leaves are where plants take up CO₂, give off water and catch sunlight. So LAI is a key input for

    * crop growth and yield models,
    * evapotranspiration and water balance models,
    * carbon cycle and climate models (LAI is one of the Essential Climate Variables),
    * monitoring forest damage, drought and recovery.

    Measuring LAI in the field is slow, so we want to estimate it from satellite images for every pixel.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(DATA, HIGHLIGHT, MODEL, df, pd, plt, show, mo):
    _bands = {"B2": 490, "B3": 560, "B4": 665, "B5": 705, "B6": 740, "B7": 783,
              "B8": 842, "B8A": 865, "B11": 1610, "B12": 2190}
    _classes = pd.cut(df.LAI, [-1, 1.5, 3, 4.5, 10], labels=["LAI < 1.5", "LAI 1.5–3", "LAI 3–4.5", "LAI > 4.5"])
    _means = df.groupby(_classes, observed=True)[list(_bands)].mean()
    _colors = ["#C9B27C", "#7FA88B", "#2E7D5B", "#0F4D2E"]

    _names = list(_bands)
    _pos = list(range(len(_names)))
    _fig, _ax = plt.subplots(figsize=(9, 4.4))
    _ax.axvspan(1.6, 2.4, color="#E9D9D9", zorder=0)        # B4 = red
    _ax.axvspan(5.6, 7.4, color="#DDE8EE", zorder=0)        # B8, B8A = NIR
    _ax.text(2, 0.47, "red", ha="center", fontsize=10, color="#8A3A3A")
    _ax.text(6.5, 0.47, "NIR", ha="center", fontsize=10, color=DATA)
    _ax.axvline(7.5, color="#BBBBBB", ls=":", lw=1)
    _ax.text(7.5, 0.11, "no surface\nbands from\n900–1550 nm", ha="center", fontsize=8, color="#8C8C8C",
             bbox=dict(fc="white", ec="none", pad=1))
    for (_name, _row), _c in zip(_means.iterrows(), _colors):
        _ax.plot(_pos[:8], _row[_names[:8]].values, "-o", color=_c, lw=2, ms=4, label=_name)
        _ax.plot(_pos[8:], _row[_names[8:]].values, "-o", color=_c, lw=2, ms=4)
    _ax.legend(frameon=False, loc="upper right", fontsize=9)
    _ax.set_xticks(_pos, [f"{b}\n{_bands[b]} nm" for b in _names], fontsize=9)
    _ax.set_xlim(-0.5, len(_names) - 0.5)
    _ax.set_ylim(0, 0.5)
    _ax.set_xlabel("Sentinel-2 band and its central wavelength")
    _ax.set_ylabel("reflectance")
    _ax.set_title("Mean Sentinel-2 reflectance of the pixels in our data, grouped by LAI", fontsize=11, loc="left")

    mo.vstack([
        mo.md(r"""
    ### Background 2 · How does reflectance change with LAI?

    Green leaves **absorb red light** (chlorophyll uses it for photosynthesis) and **scatter near-infrared (NIR) light** very strongly.
    So the more leaf layers a canopy has, the darker it looks in the red and the brighter it looks in the NIR.
    The figure shows this for the pixels in our data:
    """),
        show(_fig),
        mo.md(r"""
    The **NDVI** combines these two bands into one number:

    $$\text{NDVI} = \frac{\text{NIR} - \text{red}}{\text{NIR} + \text{red}} = \frac{B8 - B4}{B8 + B4}$$

    NDVI goes from about 0 for bare soil to almost 1 for dense vegetation. It is quick to compute, but there is a catch,
    which you will find yourself in Part 1.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(flow, mo, show):
    mo.vstack([
        mo.md(r"""
    ### Background 3 · Where do the data come from? PROSAIL in one minute

    **PROSAIL** is a radiative transfer model: a physics-based simulation of how sunlight interacts with leaves and soil.
    It combines two models. **PROSPECT** describes how a single leaf reflects and transmits light. **SAIL** puts many leaves together into a canopy above the soil.
    You choose the properties of the leaves, the canopy and the soil, and PROSAIL gives you the reflectance spectrum, which we then average into Sentinel-2 bands.
    """),
        show(flow([
            ("You choose", "leaf: chlorophyll, water\ncanopy: LAI, leaf angles\nsoil brightness, sun angle"),
            ("PROSPECT", "optical properties\nof one leaf"),
            ("SAIL", "many leaves + soil\nform a canopy"),
            ("Reflectance", "spectrum 400–2500 nm\n→ Sentinel-2 bands"),
        ], title="PROSAIL: from canopy properties to reflectance", height=2.4)),
        mo.md(r"""
    The great advantage: in a simulation we **know the true LAI** of every canopy, and we can simulate as many as we like.
    That is why SNAP was trained on PROSAIL simulations, and why we use them in this practical.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🍪 *We discuss the background questions B1–B4 together. You find them in **Hungry minds** at the end, if you want to write down your answers later.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 1 · Look at the data  ⏱ ~7 min

    👥 **Together** · We look at the data together. Follow along on your screen.

    Always look at your data before you model it. First: where are the pixels, and how does LAI change across the area?
    """)
    return


@app.cell(hide_code=True)
def _(start_button):
    # button that starts Part 1
    run_p1 = start_button("Run Part 1")
    run_p1
    return (run_p1,)


@app.cell(hide_code=True)
def _(df, mo, plt, run_p1, show):
    # two maps side by side: left LAI, right NDVI (each dot is one pixel)
    mo.stop(not run_p1.value, mo.md("*Click **▶ Run Part 1** above.*"))
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for _ax, _col in zip(_axes, ["LAI", "NDVI"]):
        # x and y give the position, the colour shows the value (yellow = low, green = high)
        _sc = _ax.scatter(df.x, df.y, c=df[_col], s=8, cmap="YlGn")
        _fig.colorbar(_sc, ax=_ax, label=_col)
        _ax.set_title(f"{_col} of the 1500 pixels")
        _ax.set_xlabel("x (pixels)")
        _ax.set_ylabel("y (pixels)")
        _ax.set_aspect("equal")
    _fig.tight_layout()
    show(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Next: how does LAI relate to NIR reflectance and to NDVI?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, df, mo, plt, run_p1, show):
    # two scatter plots: LAI against NIR (B8), and LAI against NDVI
    mo.stop(not run_p1.value, mo.md("*Click **▶ Run Part 1** above.*"))
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4))
    for _ax, _col in zip(_axes, ["B8", "NDVI"]):
        _ax.scatter(df[_col], df.LAI, s=6, alpha=0.5, color=DATA)  # alpha = a bit see-through
        _ax.set_xlabel(_col)
        _ax.set_ylabel("LAI")
    _axes[0].set_title("LAI vs. NIR reflectance (B8)")
    _axes[1].set_title("LAI vs. NDVI")
    _fig.tight_layout()
    show(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **While you look** · Are neighbouring pixels similar, or random? Which relationship looks more like a straight line: LAI vs. B8, or LAI vs. NDVI? Keep both in mind: Part 2 and Part 6 come back to them.

    🍪 *Hungry for more? Extra questions on this part wait in **Hungry minds** at the end.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 2 · Linear regression  ⏱ ~12 min

    👥 **Together**, then 🧑‍💻 **your turn** · We read the first result together. Then you try the other settings on your own.

    ### From school maths to regression

    You know the equation of a straight line from maths: $y = m \cdot x + c$.
    The **slope** $m$ says how much $y$ changes when $x$ grows by 1. The **intercept** $c$ is the value of $y$ where the line crosses the y-axis, at $x = 0$.

    In regression we write exactly the same line with different names: $\hat{y} = w \cdot x + b$.
    The slope is now called the **weight** $w$, the intercept the **bias** $b$, and the hat on $\hat{y}$ shows that it is a prediction.
    These names come from neural networks: every connection in a network has a weight like $w$, and every neuron has a bias like $b$.
    """)
    return


@app.cell(hide_code=True)
def _(line_sketch, show):
    show(line_sketch())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Learning a regression means finding the $w$ and $b$ that fit the data best.
    Before we do that, we put some pixels aside. We **train** the model on 70 % of the pixels and **test** it on the other 30 %, which the model never sees during training.
    For now we pick the test pixels at random. (We will question this choice in Part 6.)
    """)
    return


@app.cell(hide_code=True)
def _(start_button):
    # button that starts Part 2
    run_p2 = start_button("Run Part 2")
    run_p2
    return (run_p2,)


@app.cell(hide_code=True)
def _(df, mo, np, run_p2):
    mo.stop(not run_p2.value, mo.md("*Click **▶ Run Part 2** above.*"))

    # Roll a dice for every pixel: a random number between 0 and 1.
    #    Below 0.3 → test pixel (about 30 %). Otherwise → training pixel.
    #    The seed (0) makes sure everyone in the room gets the SAME "random" split.
    _rng = np.random.default_rng(0)
    is_test = _rng.random(len(df)) < 0.3  # True = test pixel, False = training pixel

    train = df[~is_test]  # ~ means "not": all pixels that are NOT test pixels
    test = df[is_test]

    all_bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    snap_bands = ["B3", "B4", "B5", "B6", "B7", "B8A", "B11", "B12"]  # the bands SNAP uses


    def evaluate(y_true, y_pred):
        """How good is a prediction? Returns RMSE and R²."""
        # make sure both are simple 1-D arrays of numbers (works for tables, arrays and tensors)
        y_true = np.asarray(y_true).ravel()
        y_pred = np.asarray(y_pred).ravel()

        errors = y_pred - y_true
        rmse = np.sqrt(np.mean(errors**2))  # root of the mean of the squared errors

        # R² = 1 − (error of our model) / (error of a lazy model that always guesses the mean)
        error_model = np.sum(errors**2)
        error_lazy = np.sum((y_true - y_true.mean()) ** 2)
        r2 = 1 - error_model / error_lazy
        return rmse, r2


    def results_table(rows):
        """Turn a list of (name, rmse, r2) into a small, pretty table."""
        lines = ["| model | RMSE | R² |", "|---|---|---|"]
        for name, rmse, r2 in rows:
            lines.append(f"| {name} | {rmse:.2f} | {r2:.2f} |")  # :.2f = two decimals
        return mo.md("\n".join(lines))


    mo.md(f"training pixels: **{len(train)}**, test pixels: **{len(test)}**")
    return all_bands, evaluate, is_test, results_table, snap_bands, test, train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **RMSE** (root mean squared error) is the typical size of the error, in the units of LAI (m² of leaves per m² of ground). Smaller is better.
    **R²** says how much of the variation in LAI the model explains. 1 is perfect. 0 means the model is no better than a lazy guess that always says "average LAI". (A really bad model can even go below 0.)

    Now we fit a line. ✏️ Pick the input band(s):
    """)
    return


@app.cell(hide_code=True)
def _(all_bands, mo):
    band_sets = {
        "B8 (NIR)": ["B8"],
        "NDVI": ["NDVI"],
        "B4, B5, B8, B11": ["B4", "B5", "B8", "B11"],
        "all 10 bands": all_bands,
    }
    bands_choice = mo.ui.radio(options=band_sets, value="B8 (NIR)", label="**Input band(s)**", inline=True)
    bands_choice
    return band_sets, bands_choice


@app.cell
def _(LinearRegression, bands_choice, evaluate, test, train):
    bands = bands_choice.value  # the input band(s), chosen with the buttons above

    # The whole "learning" happens in this one line: find the best w's and b
    linreg = LinearRegression().fit(train[bands], train.LAI)

    # Now the exam: predict LAI for the test pixels the model has never seen
    linreg_rmse, linreg_r2 = evaluate(test.LAI, linreg.predict(test[bands]))
    return bands, linreg, linreg_r2, linreg_rmse


@app.cell(hide_code=True)
def _(
    DATA,
    MODEL,
    bands,
    df,
    linreg,
    linreg_r2,
    linreg_rmse,
    mo,
    np,
    pd,
    plt,
    results_table,
    show,
    train,
):
    # show the result: weights, the table, and (for one band) the line
    _text = mo.md(
        f"weights w: `{np.round(linreg.coef_, 2)}`, bias b: `{linreg.intercept_:.2f}`"
    )
    _out = [_text, results_table([(f"linear regression {bands}", linreg_rmse, linreg_r2)])]

    # With one input band we can draw the line. With 10 bands we'd need 11 dimensions…
    if len(bands) == 1:
        _band = bands[0]
        _xs = np.linspace(df[_band].min(), df[_band].max(), 50)  # 50 x-values from min to max
        _line = linreg.predict(pd.DataFrame({_band: _xs}))  # the model's LAI for each x
        _fig, _ax = plt.subplots(figsize=(6.5, 4))
        _ax.scatter(train[_band], train.LAI, s=6, alpha=0.4, color=DATA, label="training pixels")
        _ax.plot(_xs, _line, color=MODEL, lw=3, label="regression line")
        _ax.set_xlabel(_band)
        _ax.set_ylabel("LAI")
        _ax.legend()
        _out.append(show(_fig))

    mo.vstack(_out)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Teacher note**

    **What students should see (random split, seed 0):** B8 R² 0.50 · NDVI 0.40 · B4, B5, B8, B11 0.65 · all 10 bands 0.66.

    * **B8 alone (0.50):** NIR rises with LAI, so a line captures the main trend. But NIR also depends on leaf angle, leaf structure and soil brightness, which vary across the landscape. That is the large scatter.
    * **NDVI (0.40), worse than B8:** NDVI is a better 'greenness' index, but it saturates above LAI ≈ 3. A straight line through a curve is too high in the middle and too low for dense canopies. Good moment to point out that a better input does not help if the model shape is wrong.
    * **4 bands (0.65):** red edge (B5) and SWIR (B11) add independent information, e.g. about chlorophyll and leaf water, and the combination partly corrects for soil brightness. Each band gets its own weight.
    * **All 10 bands (0.66):** almost no gain. Neighbouring bands are highly correlated, so they add little new information. And the model is still a weighted sum, so it still cannot bend. This ceiling of ~0.66 is the motivation for Part 4.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    👥 **Together** · *B8 (NIR)* is selected. We read the plot and the test R² in the table together.

    ---

    🧑‍💻 **Your turn · 5 min**

    ✏️ **Task 2.1** · Try the other three input settings above and note the test R² in the table below.

    💬 **Question 2.2** · Does it help to add more bands? Why?

    🔔 **Check-in** · When the time is up, we compare: which setting gives the best test R²?

    🍪 *Hungry for more? Extra questions on this part wait in **Hungry minds** at the end.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Solutions**

    **Task 2.1**

    | Input bands | R² (test) |
    |---|---|
    | B8 | 0.50 |
    | NDVI | 0.40 |
    | B4, B5, B8, B11 | 0.65 |
    | all 10 bands | 0.66 |

    **2.2** · Yes. More bands carry more information (e.g. red edge and SWIR in addition to NIR), so R² goes up from 0.50 (B8) to 0.65–0.66. Each band gets its own weight: this is multiple linear regression, a weighted sum of the bands. Going from 4 to 10 bands adds little, because many bands carry similar information.
    """)
    return


@app.cell(hide_code=True)
def _(LinearRegression, band_sets, evaluate, mo, results_table, test, train):
    _rows = []
    for _name, _b in band_sets.items():
        _m = LinearRegression().fit(train[_b], train.LAI)
        _rows.append((_name, *evaluate(test.LAI, _m.predict(test[_b]))))
    mo.accordion({"🔑 Task 2.1 computed live (teacher version only)": results_table(_rows)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 3 · The same regression as a single neuron  ⏱ ~12 min

    👥 **Together**, then 🧑‍💻 **your turn** · We train the neuron once together. Then you try other learning rates on your own.

    Remember the lecture: a linear regression **is** an artificial neuron with a linear activation function.
    Let's prove it. We build one neuron in PyTorch and train it with gradient descent.

    **Two small preparations:**

    1. PyTorch works with *tensors* instead of tables. A tensor is just an array of numbers.
    2. We **standardise** each input: subtract the mean, divide by the standard deviation. Then all inputs have a similar range, and gradient descent works much better.
       We compute mean and standard deviation on the training pixels only. (SNAP also scales its inputs before they enter the network.)
    """)
    return


@app.cell(hide_code=True)
def _(torch):
    def to_tensors(train, test, bands):
        """Standardise the input bands and turn everything into PyTorch tensors.

        X = the inputs (reflectance), y = what we want to predict (LAI).
        """
        # mean and standard deviation from the TRAINING pixels only
        # (the test pixels are the "exam": no peeking!)
        mean = train[bands].mean()
        std = train[bands].std()

        # standardise: now every band is centred on 0 and has a spread of about 1
        X_train = (train[bands] - mean) / std
        X_test = (test[bands] - mean) / std  # same recipe, same mean and std

        # table → tensor (float32 = the number format PyTorch likes best)
        X_train = torch.tensor(X_train.values, dtype=torch.float32)
        X_test = torch.tensor(X_test.values, dtype=torch.float32)
        # [["LAI"]] with double brackets keeps LAI as a column: one row per pixel, one value each
        y_train = torch.tensor(train[["LAI"]].values, dtype=torch.float32)
        y_test = torch.tensor(test[["LAI"]].values, dtype=torch.float32)
        return X_train, y_train, X_test, y_test
    return (to_tensors,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now the neuron. `nn.Linear(1, 1)` means: 1 input (B8), 1 output. It computes exactly $\hat{y} = w \cdot x + b$.

    The training loop below is the **learning loop** from the lecture:

    1. **Predict** with the current weights (forward pass)
    2. **Measure the error** with the loss (mean squared error)
    3. **Find the blame**: backpropagation computes how each weight should change (`loss.backward()`)
    4. **Adjust** the weights a little bit (gradient descent: `optimizer.step()`)

    …and repeat. One round through all training pixels is one **epoch**.
    At the end we compare the neuron with `LinearRegression` on the same standardised input.
    """)
    return


@app.cell(hide_code=True)
def _(lr_sketch, mo, show):
    mo.vstack([
        mo.md(r"""
    ### The learning rate

    In step 4 the weights move a little bit downhill on the loss curve. The **learning rate** sets how big this step is:
    new weight = old weight − learning rate × slope of the loss.

    * **Small learning rate:** tiny, careful steps. Training is stable but slow.
    * **Large learning rate:** big steps. Training is fast at first, but the weights can jump over the minimum, and if the steps are too big the loss even grows.
    """),
        show(lr_sketch()),
        mo.md("✏️ Pick a learning rate and watch both the loss and the weight w:"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    lr_choice = mo.ui.radio(
        options={"0.001": 0.001, "0.1": 0.1, "0.9": 0.9, "1.1": 1.1},
        value="0.1",
        label="**Learning rate**",
        inline=True,
    )
    lr_choice
    return (lr_choice,)


@app.cell(hide_code=True)
def _(start_button):
    # button that starts Part 3
    run_p3 = start_button("Run Part 3")
    run_p3
    return (run_p3,)


@app.cell
def _(lr_choice, mo, nn, run_p3, test, to_tensors, torch, train):
    mo.stop(not run_p3.value, mo.md("*Click **▶ Run Part 3** above.*"))
    learning_rate = lr_choice.value  # chosen with the buttons above
    epochs = 50  # how many times we walk through all training pixels

    X_b8, y_b8, _X_test, _y_test = to_tensors(train, test, ["B8"])

    # Meet our neuron! 1 input (B8), 1 output (LAI): it computes ŷ = w · x + b
    torch.manual_seed(0)  # same random start for everyone
    neuron = nn.Linear(1, 1)  # w and b start with random values: the neuron knows nothing yet

    _optimizer = torch.optim.SGD(neuron.parameters(), lr=learning_rate)  # SGD = plain gradient descent
    _loss_fn = nn.MSELoss()  # MSE = mean squared error, our "how wrong are we?" score

    neuron_losses = []  # notebook to keep track of the loss…
    neuron_ws = []  # …and of the weight w, after every epoch

    # The learning loop: the same four steps, again and again
    for _epoch in range(epochs):
        _y_pred = neuron(X_b8)  # 1. predict
        _loss = _loss_fn(_y_pred, y_b8)  # 2. measure the error
        _optimizer.zero_grad()  #    (wipe the blame from the last round, PyTorch would add it up otherwise)
        _loss.backward()  # 3. backpropagation: find the blame
        _optimizer.step()  # 4. adjust w and b a little bit
        neuron_losses.append(_loss.item())  # .item() turns a 1-number tensor into a normal number
        neuron_ws.append(neuron.weight.item())
    return X_b8, epochs, learning_rate, neuron, neuron_losses, neuron_ws, y_b8


@app.cell(hide_code=True)
def _(
    HIGHLIGHT,
    LinearRegression,
    MODEL,
    X_b8,
    epochs,
    learning_rate,
    mo,
    neuron,
    neuron_losses,
    neuron_ws,
    plt,
    show,
    y_b8,
):
    _w = neuron.weight.item()
    _b = neuron.bias.item()

    # The finish line: the same line, found directly (no steps) by linear regression
    _check = LinearRegression().fit(X_b8.numpy(), y_b8.numpy())
    _w_check = _check.coef_[0][0]
    _b_check = _check.intercept_[0]

    # left plot: the loss over the epochs
    _fig, (_ax, _ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _ax.plot(neuron_losses, color=MODEL, lw=2)
    _ax.set_xlabel("epoch")
    _ax.set_ylabel("training loss (MSE)")
    _ax.set_title(f"loss, learning rate = {learning_rate}")
    _ax.set_yscale("log")  # log scale: big and small losses both stay visible

    # right plot: the weight w over the epochs, with the finish line in grey
    _ax2.axhline(_w_check, color="grey", ls="--", lw=1)
    _ax2.text(epochs - 1, _w_check, "  w of the linear regression", va="bottom", ha="right", fontsize=9, color="grey")
    _ax2.plot(neuron_ws, "-o", color=HIGHLIGHT, lw=1.5, ms=3)
    _ax2.set_xlabel("epoch")
    _ax2.set_ylabel("weight w")
    _ax2.set_title("how the weight w changes")
    if abs(neuron_ws[-1]) > 10:  # training exploded: squeeze the y-axis so we still see something
        _ax2.set_yscale("symlog")
    _fig.tight_layout()

    mo.vstack([
        show(_fig),
        mo.md(f"""
    | | w | b |
    |---|---|---|
    | linear regression | {_w_check:.3f} | {_b_check:.3f} |
    | single neuron after {epochs} epochs | {_w:.3f} | {_b:.3f} |

    training loss after {epochs} epochs: **{neuron_losses[-1]:.3f}**
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Teacher note**

    **What happens with each learning rate (B8 as input, 50 epochs, target: w = 0.830, b = 3.352):**

    * **0.001:** loss falls only from 9.2 to 7.7. After 50 epochs w = 0.07 and b = 0.81, far from the target. Training works, but would need thousands of epochs.
    * **0.1:** reaches w = 0.830 and b = 3.352 exactly. Loss 0.605, the same as the linear regression. Smooth, fast convergence.
    * **0.9:** also reaches exactly the same w and b, and the loss curve looks almost identical to 0.1. The difference is only visible in the right plot: w overshoots and jumps from one side of the target to the other, with shrinking jumps. (Mathematical detail: with standardised input, each step multiplies the distance to the minimum by (1 − 2·lr), which is +0.8 for lr = 0.1 and −0.8 for lr = 0.9. Same size, opposite sign, so the loss is the same but the weight zig-zags.)
    * **1.1:** the factor becomes −1.2, so each step overshoots further than the last. w ends at about −7000, the loss at ~5·10⁸. Training diverges. In real projects this shows up as a loss of `nan` or `inf`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    👥 **Together** · The learning rate `0.1` is selected. We watch the loss curve and the values of w and b together.

    ---

    🧑‍💻 **Your turn · 6 min**

    ✏️ **Task 3.1** · Now try the other three learning rates: `0.001`, `0.9` and `1.1`. Watch the loss curve and the values of w and b.

    💬 **Question 3.3** · Describe what happens with a very small and with a too large learning rate.

    🔔 **Check-in** · Which learning rate would you pick, and what goes wrong with the others?

    🍪 *Hungry for more? Extra questions on this part wait in **Hungry minds** at the end.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Solutions**

    **3.3** · 0.001: the steps are tiny. After 50 epochs the loss has barely moved and w, b are still far off. 0.1: the loss drops quickly and flattens, w goes straight to the target. 0.9: w jumps back and forth over the target (right plot), but the jumps get smaller and it still arrives. 1.1: every step overshoots more than the last, the loss explodes. Training diverges.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 4 · A small neural network  ⏱ ~20 min

    👥 **Short intro together**, then 🧑‍💻 **your turn** in 4a and in 4b.

    Now we add a **hidden layer**, the step from one neuron to a network. To keep things readable we use helper functions:

    * `make_network(...)` builds a network with hidden layers of your chosen size and activation function.
    * `train_model(...)` runs the same learning loop as in Part 3 and records the loss on the training and the test pixels.

    Instead of plain gradient descent we use **Adam**. Adam is a smarter version of gradient descent that adjusts the step size by itself. It is the standard choice for neural networks.
    """)
    return


@app.cell
def _(nn, torch):
    # the activation functions, by name ("none" = no bend at all)
    ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, None: nn.Identity}


    def make_network(n_inputs, hidden=16, layers=1, activation="relu"):
        """Build a network: inputs → hidden layer(s) → 1 output neuron (LAI).

        Example: make_network(4, hidden=5, layers=1, activation="tanh")
        → 4 bands go in, 5 tanh neurons in the middle, 1 LAI value comes out.
        """
        parts = []  # the network is a stack of building blocks, like LEGO
        size = n_inputs  # how many numbers flow into the next layer
        for _ in range(layers):
            parts.append(nn.Linear(size, hidden))  # a layer of neurons: weighted sums + bias
            parts.append(ACTIVATIONS[activation]())  # …followed by the bend
            size = hidden  # the next layer gets `hidden` numbers as input
        # output neuron: no bend, so it can give any LAI value
        parts.append(nn.Linear(size, 1))
        return nn.Sequential(*parts)  # Sequential = "run these blocks one after the other"


    def train_model(model, X_train, y_train, X_val, y_val, learning_rate=0.01, epochs=500):
        """The learning loop from Part 3, now with Adam.

        After every epoch we also check the loss on pixels the model does NOT learn from
        (validation). Returns both losses for every epoch.
        """
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        loss_fn = nn.MSELoss()
        history = {"train": [], "val": []}
        for epoch in range(epochs):
            loss = loss_fn(model(X_train), y_train)  # 1 + 2: predict and measure the error
            optimizer.zero_grad()
            loss.backward()  # 3: backpropagation
            optimizer.step()  # 4: adjust
            # a quick look at the validation pixels. `no_grad` = "only look, don't learn"
            with torch.no_grad():
                val_loss = loss_fn(model(X_val), y_val)
            history["train"].append(loss.item())
            history["val"].append(val_loss.item())
        return history
    return make_network, train_model


@app.cell(hide_code=True)
def _(HIGHLIGHT, MODEL, plt, torch):
    def plot_history(history, title="", log=True, ylim=None, mark_epoch=None):
        """Draw the learning curves: training and validation loss over the epochs."""
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(history["train"], color=MODEL, lw=2, label="training loss")
        ax.plot(history["val"], color=HIGHLIGHT, lw=2, label="validation loss")
        if mark_epoch is not None:
            ax.axvline(mark_epoch, color="grey", ls="--", lw=1)
        if log:
            ax.set_yscale("log")
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss (MSE)")
        ax.set_title(title)
        ax.legend()
        return fig


    def predict(model, X):
        """Ask a trained model for LAI values. Returns a plain array of numbers."""
        with torch.no_grad():  # only predicting, not learning
            return model(X).numpy().ravel()
    return plot_history, predict


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4a · Can a network bend the line?

    We use NDVI as the only input, because then we can draw the result as a curve.
    We compare one neuron (= linear regression) with a network that has one hidden layer.

    Remember the activation functions from the lecture. Each hidden neuron first computes a weighted sum $z$, then passes it through one of these functions:
    """)
    return


@app.cell(hide_code=True)
def _(activation_sketch, mo, show):
    mo.vstack([
        show(activation_sketch()),
        mo.md(r"""
    * **none (linear):** passes $z$ on unchanged, so the neuron stays a linear regression. We use it in the output neuron, because LAI can be any number.
    * **sigmoid:** squeezes everything into 0 … 1, smooth S-shape.
    * **tanh:** the same S-shape, but from −1 to 1. SNAP uses tanh.
    * **ReLU:** sets negative values to 0 and keeps the rest. Simple, fast and today's standard choice in hidden layers.

    All of them except the first one are **bent** (nonlinear). That is what lets a network draw curves.

    ✏️ Change the number of hidden neurons and the activation function:
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    hidden_4a = mo.ui.slider(steps=[1, 2, 4, 16, 64], value=16, label="**Hidden neurons**", show_value=True)
    activation_4a = mo.ui.radio(
        options={"none (linear)": None, "sigmoid": "sigmoid", "tanh": "tanh", "ReLU": "relu"},
        value="ReLU",
        label="**Activation function**",
        inline=True,
    )
    mo.hstack([hidden_4a, activation_4a], justify="start", gap=3)
    return activation_4a, hidden_4a


@app.cell(hide_code=True)
def _(start_button):
    # button that starts Part 4a
    run_p4a = start_button("Run Part 4a")
    run_p4a
    return (run_p4a,)


@app.cell(hide_code=True)
def _(
    run_p4a,
    DATA,
    HIGHLIGHT,
    MODEL,
    activation_4a,
    df,
    evaluate,
    hidden_4a,
    make_network,
    mo,
    np,
    plt,
    predict,
    results_table,
    show,
    test,
    to_tensors,
    torch,
    train,
    train_model,
):
    mo.stop(not run_p4a.value, mo.md("*Click **▶ Run Part 4a** above.*"))
    hidden_neurons = hidden_4a.value  # chosen with the slider above
    activation = activation_4a.value  # chosen with the buttons above

    _X_train, _y_train, _X_test, _y_test = to_tensors(train, test, ["NDVI"])

    # Contestant 1: a single neuron (0 hidden layers = linear regression)
    torch.manual_seed(0)
    _single = make_network(1, layers=0)
    train_model(_single, _X_train, _y_train, _X_test, _y_test)

    # Contestant 2: a network with one hidden layer (your settings)
    torch.manual_seed(0)
    _net = make_network(1, hidden=hidden_neurons, activation=activation)
    train_model(_net, _X_train, _y_train, _X_test, _y_test)

    # To draw each model as a curve, we ask it for LAI at 200 NDVI values from min to max.
    # The models were trained on standardised NDVI, so we standardise these values the same way.
    _ndvi = np.linspace(df.NDVI.min(), df.NDVI.max(), 200)
    _ndvi_std = (_ndvi - train.NDVI.mean()) / train.NDVI.std()
    _ndvi_std = torch.tensor(_ndvi_std, dtype=torch.float32).reshape(-1, 1)  # 200 rows, 1 column
    _fig, _ax = plt.subplots(figsize=(7, 4.5))
    _ax.scatter(train.NDVI, train.LAI, s=6, alpha=0.3, color=DATA, label="training pixels")
    _ax.plot(_ndvi, predict(_single, _ndvi_std), color=HIGHLIGHT, lw=3, label="one neuron")
    _ax.plot(_ndvi, predict(_net, _ndvi_std), color=MODEL, lw=3,
             label=f"network ({hidden_neurons} hidden, {activation})")
    _ax.set_ylim(-1, 8)
    _ax.set_xlabel("NDVI")
    _ax.set_ylabel("LAI")
    _ax.legend()

    mo.vstack([
        show(_fig),
        results_table([
            ("one neuron", *evaluate(_y_test, predict(_single, _X_test))),
            ("network", *evaluate(_y_test, predict(_net, _X_test))),
        ]),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Teacher note**

    **Test R² with NDVI as the only input** (one neuron: 0.39):

    | hidden neurons | 1 | 2 | 4 | 16 | 64 |
    |---|---|---|---|---|---|
    | none (linear) | 0.40 | 0.40 | 0.40 | 0.40 | 0.40 |
    | sigmoid | 0.44 | 0.55 | 0.55 | 0.57 | 0.58 |
    | tanh | 0.33 | 0.51 | 0.57 | 0.58 | 0.59 |
    | ReLU | −0.34 | 0.56 | 0.58 | 0.59 | 0.58 |

    * **none:** a straight line for every number of neurons. The best visual proof that layers without bends collapse into one linear regression.
    * **1 neuron:** ReLU fails completely here (R² < 0). One bend is not enough, and the neuron is 'off' for part of the NDVI range. Sigmoid and tanh with one neuron give one S-shaped bend, which already helps a bit.
    * **2–4 neurons:** the curve can follow the saturation. With ReLU you can often see the kinks.
    * **≥ 16 neurons:** no further gain. The limit (~0.58) is now the information in NDVI itself, not the model. Different pixels with the same NDVI can have very different LAI once NDVI saturates.
    * **sigmoid vs. tanh vs. ReLU:** with enough neurons they end up very similar. The choice matters more for deep networks and training speed than for this small example.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    👥 **Together** · 16 hidden neurons with ReLU are selected. We look once at how the network curve differs from the straight line.

    ---

    🧑‍💻 **Your turn · 6 min**

    ✏️ **Task 4.1** · Change the number of hidden neurons (1, 2, 4, 16, 64) and watch the curve.

    ✏️ **Task 4.2** · Set 16 hidden neurons and activation *none (linear)*. Then try *sigmoid*, *tanh* and *ReLU*.

    💬 **Question 4.2** · What happens without a bent activation function (*none*)? Why? Do sigmoid, tanh and ReLU give very different results here?

    🔔 **Check-in** · How many hidden neurons do you need to follow the curve, and which activation fails?

    🍪 *Hungry for more? Extra questions on this part wait in **Hungry minds** at the end.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Solutions**

    **4.2** · Without a bent activation function the network gives a straight line again, exactly like the single neuron. Two linear steps in a row are just one linear step, so any number of layers collapses into one linear regression. Sigmoid, tanh and ReLU give very similar results once there are enough neurons; with only 1 neuron ReLU fails.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4b · All bands as input, and the SNAP architecture

    🧑‍💻 **Your turn · 9 min** · Work through this part on your own, up to Questions 4.4–4.5.

    Now we use several bands, just like the linear regression at the end of Part 2. Does the network beat the linear regression?

    ✏️ Change the settings of the network. Then **build the SNAP architecture**: SNAP bands, 1 hidden layer, 5 neurons, tanh.
    """)
    return


@app.cell(hide_code=True)
def _(all_bands, mo, snap_bands):
    inputs_4b = mo.ui.radio(
        options={"all 10 bands": all_bands, "SNAP bands (B3–B7, B8A, B11, B12)": snap_bands},
        value="all 10 bands",
        label="**Input bands**",
        inline=True,
    )
    hidden_4b = mo.ui.slider(steps=[2, 4, 5, 8, 16, 32, 64, 128], value=32, label="**Hidden neurons per layer**", show_value=True)
    layers_4b = mo.ui.slider(1, 3, value=2, label="**Hidden layers**", show_value=True)
    activation_4b = mo.ui.radio(options={"ReLU": "relu", "tanh": "tanh"}, value="ReLU", label="**Activation**", inline=True)
    lr_4b = mo.ui.radio(
        options={"0.0001": 0.0001, "0.001": 0.001, "0.01": 0.01, "0.1": 0.1},
        value="0.01",
        label="**Learning rate**",
        inline=True,
    )
    epochs_4b = mo.ui.slider(steps=[50, 100, 250, 500, 1000, 2000], value=500, label="**Epochs**", show_value=True)
    mo.vstack([
        inputs_4b,
        mo.hstack([hidden_4b, layers_4b, activation_4b], justify="start", gap=3),
        mo.hstack([lr_4b, epochs_4b], justify="start", gap=3),
    ])
    return activation_4b, epochs_4b, hidden_4b, inputs_4b, layers_4b, lr_4b


@app.cell(hide_code=True)
def _(start_button):
    # button that starts Part 4b
    run_p4b = start_button("Run Part 4b")
    run_p4b
    return (run_p4b,)


@app.cell(hide_code=True)
def _(
    run_p4b,
    DATA,
    LinearRegression,
    activation_4b,
    epochs_4b,
    evaluate,
    hidden_4b,
    inputs_4b,
    layers_4b,
    lr_4b,
    make_network,
    mo,
    plot_history,
    plt,
    predict,
    results_table,
    show,
    test,
    to_tensors,
    torch,
    train,
    train_model,
):
    mo.stop(not run_p4b.value, mo.md("*Click **▶ Run Part 4b** above.*"))
    bands_4b = inputs_4b.value  # all settings come from the controls above
    _X_train, _y_train, _X_test, _y_test = to_tensors(train, test, bands_4b)

    # build and train your network
    torch.manual_seed(0)
    _net = make_network(
        len(bands_4b),
        hidden=hidden_4b.value,
        layers=layers_4b.value,
        activation=activation_4b.value,
    )
    _history = train_model(_net, _X_train, _y_train, _X_test, _y_test, lr_4b.value, epochs_4b.value)

    # count all weights and biases in the network (numel = "number of elements")
    _n_weights = sum(p.numel() for p in _net.parameters())

    # the old champion from Part 2, on the same bands
    _linreg = LinearRegression().fit(train[bands_4b], train.LAI)
    _pred_lin = _linreg.predict(test[bands_4b])
    _pred_net = predict(_net, _X_test)

    # predicted vs. true LAI: a perfect model would put every dot on the grey 1:1 line
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for _ax, _pred, _name in zip(_axes, [_pred_lin, _pred_net], ["linear regression", "neural network"]):
        _ax.scatter(test.LAI, _pred, s=6, alpha=0.5, color=DATA)
        _ax.plot([0, 7], [0, 7], "--", color="grey")  # the 1:1 line
        _ax.set_xlabel("true LAI")
        _ax.set_title(_name)
    _axes[0].set_ylabel("predicted LAI")
    _fig.tight_layout()

    mo.vstack([
        mo.hstack([
            show(plot_history(_history, f"{layers_4b.value} hidden layer(s) with {hidden_4b.value} neurons")),
            mo.vstack([
                results_table([
                    (f"linear regression, {len(bands_4b)} bands", *evaluate(test.LAI, _pred_lin)),
                    (f"neural network, {len(bands_4b)} bands", *evaluate(_y_test, _pred_net)),
                ]),
                mo.md(f"The network has **{_n_weights}** weights and biases."),
            ]),
        ], align="center"),
        show(_fig),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Teacher note**

    **Typical results (all 10 bands, linear regression: 0.66):**

    | setting | test R² | final training / validation loss |
    |---|---|---|
    | default: 2 × 32, ReLU, lr 0.01, 500 epochs | 0.76 | 0.29 / 0.27 |
    | same with tanh | 0.77 | 0.29 / 0.27 |
    | SNAP: SNAP bands, 1 × 5, tanh | 0.72 | |
    | 1 × 2, ReLU | 0.74 | 0.37 / 0.31 |
    | lr 0.1 | 0.73 | 0.22 / 0.31 |
    | lr 0.001 | 0.75 | 0.33 / 0.29 |
    | lr 0.0001 | −2.5 | 4.5 / 4.1 (far from converged) |
    | only 50 epochs | 0.68 | 0.45 / 0.37 (underfitting) |
    | 3 × 128, 2000 epochs | 0.53 | 0.01 / 0.54 (overfitting) |

    Points worth discussing: a much bigger network is **not** better here. 3 × 128 neurons trained long enough memorise the training pixels (training loss ≈ 0) and get worse on the test pixels. This is a nice bridge to Part 5. The SNAP network has 51 parameters instead of 1441 and loses only ~0.04 R².
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ✏️ **Task 4.3** · Play with the settings: more or fewer neurons, 1 or 3 layers, a learning rate of `0.1` or `0.0001`, more epochs. Which setting makes things worse?

    ✏️ **Task 4.4** · Build the SNAP architecture (SNAP bands, 1 layer, 5 neurons, tanh, learning rate 0.01, 500 epochs).

    💬 **Questions 4.4–4.5**

    * **4.4** · Compare the SNAP architecture with the default network (2 layers × 32 neurons). How many weights does each have, and how do they score?
    * **4.5** · The SNAP network is tiny. Why might its developers have chosen such a small network for a product used worldwide? (Make a guess. Part 6 will help.)

    🔔 **Check-in** · How many weights do the SNAP network and the default network have, and which one scores better?

    🍪 *Hungry for more? Extra questions on this part wait in **Hungry minds** at the end.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Solutions**

    **4.4** · Default network: 1441 weights and biases, R² ≈ 0.76. SNAP architecture: only 51 weights and biases, R² ≈ 0.72 on the random split. With about 30 times fewer parameters it is only slightly worse here.

    **4.5** · Open question (a guess is fine). Good reasons: a small network is fast to apply to billions of pixels, it is more stable, and it is less likely to learn details of the simulated training data that do not exist in reality, so it may generalise better to new places and conditions.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 5 · Overfitting  ⏱ ~9 min

    🧑‍💻 **Your turn · 6 min** · Work through this part on your own, up to Question 5.1.

    Remember from the lecture: a good model learns the **trend** and ignores the noise.
    A model that is too simple misses the trend (**underfitting**). A model that is too flexible also learns the noise of its training data (**overfitting**).
    You can see this not only in the fitted curve, but also in the **learning curves**: training loss and validation loss over the epochs.
    """)
    return


@app.cell(hide_code=True)
def _(fit_sketch, show):
    show(fit_sketch())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    * **Underfitting:** both losses stay high and close together. The model is too simple, more training does not help.
    * **Good fit:** both losses go down and stay close together.
    * **Overfitting:** the training loss keeps falling, but the validation loss stops falling and goes up again. The gap between them grows.

    Now let's provoke overfitting. What happens if we have **very few** training pixels but a **big** network?
    We train a network with 64 hidden neurons on only 25 pixels. That network has 385 weights and biases, far more than 25 pixels can pin down.
    We use the test pixels for **validation**.

    > **A small confession.** In Parts 4 and 5 we took a shortcut: we used the *same* pixels to watch the learning curves, to pick good settings, and to report the final score.
    > That makes the score a bit too optimistic, because we chose the settings that happened to work well on exactly these pixels.
    > In a real project you keep **three** groups: *training* pixels (to learn the weights), *validation* pixels (to choose settings and to stop training at the right moment), and *test* pixels that stay locked away until the very end.

    ✏️ Change the number of training pixels:
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    n_train_choice = mo.ui.slider(steps=[25, 50, 100, 300, 1000], value=25, label="**Training pixels**", show_value=True)
    n_train_choice
    return (n_train_choice,)


@app.cell(hide_code=True)
def _(start_button):
    # button that starts Part 5
    run_p5 = start_button("Run Part 5")
    run_p5
    return (run_p5,)


@app.cell(hide_code=True)
def _(
    run_p5,
    make_network,
    mo,
    n_train_choice,
    np,
    plot_history,
    show,
    test,
    to_tensors,
    torch,
    train,
    train_model,
):
    mo.stop(not run_p5.value, mo.md("*Click **▶ Run Part 5** above.*"))
    n_train_pixels = n_train_choice.value  # chosen with the slider above
    four_bands = ["B4", "B5", "B8", "B11"]

    # pick only a handful of training pixels at random
    _small_train = train.sample(n_train_pixels, random_state=1)
    _X_small, _y_small, _X_val, _y_val = to_tensors(_small_train, test, four_bands)

    # a big network for so few pixels: what could possibly go wrong?
    torch.manual_seed(0)
    _big_net = make_network(len(four_bands), hidden=64, layers=1, activation="tanh")
    _history = train_model(_big_net, _X_small, _y_small, _X_val, _y_val, learning_rate=0.01, epochs=1000)

    # in which epoch was the validation loss lowest? (argmin = "position of the smallest value")
    _best = int(np.argmin(_history["val"]))
    mo.vstack([
        show(plot_history(_history, f"{n_train_pixels} training pixels, 64 hidden neurons",
                          log=False, ylim=(0, 3), mark_epoch=_best)),
        mo.md(f"lowest validation loss: **{_history['val'][_best]:.2f}** after {_best} epochs "
              f"→ at the end: **{_history['val'][-1]:.2f}**"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Teacher note**

    **What students should see** (4 bands, 64 tanh neurons, 1000 epochs):

    | training pixels | best epoch | lowest validation loss | validation loss at the end | training loss at the end |
    |---|---|---|---|---|
    | 25 | 39 | 0.73 | 1.50 | 0.00 |
    | 50 | 202 | 0.39 | 0.94 | 0.02 |
    | 100 | 176 | 0.38 | 0.92 | 0.04 |
    | 300 | 493 | 0.32 | 0.35 | 0.27 |
    | 1000 | 999 | 0.29 | 0.29 | 0.34 |

    * **25–100 pixels:** textbook overfitting. The training loss drops to almost zero, the validation loss reaches a minimum early and then climbs again. The gap is the 'memorised noise'.
    * **300 pixels:** the curves stay close, a small rise at the end at most.
    * **1000 pixels:** no overfitting at all. The validation loss is still falling at epoch 1000, and it is even slightly *below* the training loss. That can happen by chance, but it also hints that the random validation pixels are easy: many are 'twins' of training pixels. A good link to Part 6.
    * **Underfitting** does not appear here. You can show it in Part 4b with only 50 epochs, or with a learning rate of 0.0001: both losses stay high and close together.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ✏️ **Task 5.1** · Change the number of training pixels and watch the two curves.

    💬 **Question 5.1** · How can you see in the plot that the network is overfitting?

    🔔 **Check-in** · Below how many training pixels does the network overfit clearly?

    🍪 *Hungry for more? Extra questions on this part wait in **Hungry minds** at the end.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Solutions**

    **5.1** · The training loss keeps going down (almost to zero), but the validation loss reaches its lowest point early (dashed line) and then goes up again. The network memorises its few training pixels instead of learning the general relationship.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Wrap-up: what to take home

    Congratulations, you have just built a mini version of the SNAP LAI processor! If you remember only a few things from today, make it these:

    * **A neural network is a stack of regressions with bends in between.** One neuron is a linear regression, the activation function adds the bend, and layers of neurons can follow curves like the NDVI saturation.
    * **Learning is just careful downhill walking.** Predict, measure the error, find the blame, adjust, and repeat. The learning rate decides how big the steps are.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What's next?** So far, every pixel was handled on its own. But a pixel's neighbours tell us a lot, as you saw in Part 1.
    Next week, convolutional neural networks use exactly this spatial context.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 6 (optional) · Random vs. spatial validation  ⏱ ~15 min

    *Finished early? This part is optional. It shows how to test honestly whether a model also works in places it has never seen.*

    🧑‍💻 **On your own**, if you have time left.

    SNAP is applied to Sentinel-2 images all over the world, so it has to work in places it has never seen.
    How do we test that? So far we picked our test pixels at random. But in Part 1 we saw that **neighbouring pixels are very similar**.
    With a random split, almost every test pixel has a "twin" right next to it in the training data.

    Let's compare two ways to split the data:

    * **Random split:** 30 % of the pixels, picked at random (as before).
    * **Spatial split:** all pixels in one part of the study area. The model never sees this region during training.

    **Why does this matter?** A random test pixel is usually only one or two pixels (20–40 m) away from a training pixel.
    It has almost the same soil, the same leaves and almost the same LAI. So the model can do well by "recognising" a place it has already seen.
    In a spatial split, the test pixels are hundreds of metres away from the nearest training pixel. Soil, leaf properties and LAI can be different there,
    so the model really has to **generalise**. This is the situation SNAP is in every day: it is applied to places that were never part of its training data.

    We train **two networks** on both splits: your default network from Part 4b (2 layers × 32 neurons, ReLU, all bands) and the SNAP architecture (1 layer × 5 neurons, tanh, SNAP bands).

    ✏️ Pick the test region for the spatial split:
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    region_choice = mo.ui.dropdown(
        options={
            "east (x ≥ 84)": "east",
            "west (x < 36)": "west",
            "north (y ≥ 84)": "north",
            "south (y < 36)": "south",
        },
        value="east (x ≥ 84)",
        label="**Test region**",
    )
    region_choice
    return (region_choice,)


@app.cell(hide_code=True)
def _(start_button):
    # button that starts Part 6
    run_p6 = start_button("Run Part 6")
    run_p6
    return (run_p6,)


@app.cell(hide_code=True)
def _(DATA, HIGHLIGHT, NearestNeighbors, df, is_test, mo, np, plt, region_choice, run_p6, show):
    mo.stop(not run_p6.value, mo.md("*Click **▶ Run Part 6** above.*"))
    # True/False for every pixel: is it inside the chosen test region?
    test_region = {
        "east": df.x >= 84,
        "west": df.x < 36,
        "north": df.y >= 84,
        "south": df.y < 36,
    }[region_choice.value]

    # the two ways to pick test pixels, side by side
    splits = {"random split": is_test, "spatial split": test_region}

    # map 1: where are the training and test pixels?
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for _ax, (_name, _mask) in zip(_axes, splits.items()):
        _ax.scatter(df.x[~_mask], df.y[~_mask], s=6, color=DATA, label="training")
        _ax.scatter(df.x[_mask], df.y[_mask], s=6, color=HIGHLIGHT, label="test")
        _ax.set_title(f"{_name}  ({_mask.sum()} test pixels)")
        _ax.set_aspect("equal")
        _ax.set_xticks([])
        _ax.set_yticks([])
    _axes[0].legend(loc="lower left")
    _fig.tight_layout()

    # plot 2: how far is each test pixel from its nearest training pixel?
    _xy = df[["x", "y"]]  # pixel positions
    _fig2, _ax = plt.subplots(figsize=(7, 3))
    for (_name, _mask), _c in zip(splits.items(), [DATA, HIGHLIGHT]):
        # "learn" where the training pixels are, then ask: who is the closest one to each test pixel?
        _finder = NearestNeighbors(n_neighbors=1).fit(_xy[~_mask])
        _dist, _ = _finder.kneighbors(_xy[_mask])  # distance in pixels
        _dist_m = _dist.ravel() * 20  # 1 pixel = 20 m
        _ax.hist(_dist_m, bins=np.arange(0, 900, 20), color=_c, alpha=0.75,
                 label=f"{_name} (median {np.median(_dist_m):.0f} m)")
    _ax.set_xlabel("distance from a test pixel to the nearest training pixel (m)")
    _ax.set_ylabel("number of test pixels")
    _ax.legend(frameon=False, fontsize=9)
    _fig2.tight_layout()
    mo.vstack([show(_fig), show(_fig2)])
    return (splits,)


@app.cell(hide_code=True)
def _(
    DATA,
    HIGHLIGHT,
    all_bands,
    df,
    evaluate,
    make_network,
    mo,
    pd,
    plt,
    predict,
    snap_bands,
    splits,
    to_tensors,
    torch,
    train_model,
    show,
):
    # our two contestants: (bands, hidden neurons, hidden layers, activation)
    networks = {
        "default (2 × 32, ReLU)": (all_bands, 32, 2, "relu"),
        "SNAP (1 × 5, tanh)": (snap_bands, 5, 1, "tanh"),
    }

    # 2 networks × 2 splits = 4 trainings (this takes a few seconds, grab a coffee)
    r2_results = {}  # will look like {"SNAP (1 × 5, tanh)": {"random split": 0.8, ...}, ...}
    for _net_name, (_bands, _hidden, _layers, _act) in networks.items():
        r2_results[_net_name] = {}
        for _split_name, _mask in splits.items():
            _X_tr, _y_tr, _X_te, _y_te = to_tensors(df[~_mask], df[_mask], _bands)
            torch.manual_seed(0)
            _model = make_network(len(_bands), hidden=_hidden, layers=_layers, activation=_act)
            train_model(_model, _X_tr, _y_tr, _X_te, _y_te, learning_rate=0.01, epochs=500)
            _rmse, _r2 = evaluate(_y_te, predict(_model, _X_te))
            r2_results[_net_name][_split_name] = float(_r2)  # float(): a plain Python number

    # turn the results into a table: one row per split, one column per network
    _r2_table = pd.DataFrame(r2_results).round(2)

    # …and draw it as a bar chart (bars below 0 are cut off at 0)
    _fig, _ax = plt.subplots(figsize=(6.5, 3.8))
    _r2_table.clip(lower=0).plot.bar(ax=_ax, color=[DATA, HIGHLIGHT], rot=0, width=0.72)
    for _bars in _ax.containers:
        _ax.bar_label(_bars, fmt="%.2f", fontsize=9)  # write the number on top of each bar
    _ax.set_ylabel("R² on the test pixels")
    _ax.set_ylim(0, 1)
    _ax.legend(frameon=False, loc="upper right", fontsize=9)

    mo.hstack([show(_fig), mo.plain(_r2_table.T)], align="center", justify="start", gap=2)  # plain = a simple table
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Teacher note**

    **R² on the test pixels (500 epochs, seed 0):**

    | network | random | east | west | north | south |
    |---|---|---|---|---|---|
    | default (2 × 32, ReLU, 10 bands) | 0.76 | 0.38 | 0.62 | 0.56 | 0.60 |
    | SNAP (1 × 5, tanh, 8 bands) | 0.72 | 0.55 | 0.63 | 0.65 | 0.64 |

    **What happens:** with the random split, the median distance from a test pixel to the nearest training pixel is 40 m (2 pixels). With the spatial splits it is about 360 m, and 10 % of the test pixels are more than ~650 m away. The model cannot rely on 'twins' any more.

    **Why is east the hardest region?** The landscape was simulated with gradients from west to east: the soil gets drier and brighter, and chlorophyll content and leaf angles change. The eastern block therefore contains the brightest soils and the most extreme leaf properties. A model trained on the rest has to **extrapolate** there, i.e. predict outside the range of conditions it has seen. The large network extrapolates badly (0.38), the small network much better (0.55).

    **Why does the small network win?** Fewer parameters mean a smoother, simpler relationship between reflectance and LAI. It cannot adapt to local details of the training area, which costs a little on the random split but pays off in a new region. This is a typical bias–variance trade-off, and a good argument for why operational products like SNAP use small networks. The pattern holds for all four regions. With other random starts the exact numbers change by a few hundredths.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ✏️ **Task 6.1** · Try all four test regions. The maps and the results update by themselves.

    💬 **Questions**

    * **6.1** · Why are the results of the spatial split lower, although we use the same networks and the same data?
    * **6.3** · You want to make an LAI map for a whole region, including areas without field data. Which number would you report, and why?
    * **6.4** · Go back to question 4.5. Would you now give a different answer? And how should a product like SNAP be tested before people use it?

    🍪 *Hungry for more? Extra questions on this part wait in **Hungry minds** at the end.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Solutions**

    **6.1** · With the random split, test pixels have very similar neighbours in the training data, so the model only needs to 'recognise' places it has already seen. In the spatial split the test region is new: soil and leaf properties are a bit different there, so the model has to generalise. That is harder, and the random split hides this.

    **6.3** · The spatial result. It tells you how well the model works in places it has not seen, which is what a map of a whole region needs. The random split would make the model look better than it is.

    **6.4** · Yes: a small network is not only cheaper, it can also generalise better, and the spatial split shows this. A product like SNAP must be tested on independent data from places (and times) that were not used for training, ideally real field measurements from many regions and vegetation types (e.g. Brown et al., 2021).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Take-home from Part 6: a model is only as good as its honest test.** Random test pixels next to training pixels make every model look great. If your map covers places without field data, test it on places it has never seen.

    **A small story to remember this.** In 2016, Ribeiro and colleagues trained an image classifier to tell huskies from wolves. At first sight it seemed to work. Then they looked at *what* the model was looking at: not the animals, but the background. In their training images, the wolves stood in snow, so the model had simply learned "snow = wolf". (They built this trap on purpose, to test whether people would notice.) Your model in this part can fall into the same kind of trap: it can learn the place instead of the plants. An honest test is how you catch it.

    *Source of the story: Ribeiro, M. T., Singh, S. & Guestrin, C. (2016). "Why should I trust you?" Explaining the predictions of any classifier. Proceedings of the 22nd ACM SIGKDD Conference, 1135–1144.*
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## 🍪 Hungry minds

    Done early, or curious for more? These extra questions go a bit deeper. They are optional during the session and good for revising afterwards.
    The numbers match the parts, so you can always scroll back to the plots they refer to.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    💬 **Background (Part 0)**

    * **B1** · A winter wheat field in early spring and the same field in early summer: which one has the higher LAI, and roughly which values would you expect?
    * **B2** · Look at the figure in Background 2. Which bands change most when LAI increases, and in which direction?
    * **B3** · Make a prediction: in the red band, the difference between LAI 3–4.5 and LAI > 4.5 is already very small. What does this mean for NDVI in dense canopies?
    * **B4** · Training on simulated data has a big advantage, but also a risk. Name one of each.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Solutions**

    **B1** · Early summer. In early spring the plants are small and much soil is visible, so LAI is low (roughly 0.5–1.5). At full canopy in early summer, wheat typically reaches an LAI of about 4–6.

    **B2** · NIR (B6–B8A) goes up strongly with LAI, because more leaf layers scatter more NIR light. Red (B4) goes down, because chlorophyll absorbs red light. Green, red edge (B5) and SWIR (B11, B12) also decrease a bit; SWIR is mainly affected by leaf water.

    **B3** · Red cannot get much darker than it already is, and NIR grows only slowly at high LAI. So NDVI hardly changes any more in dense canopies: it saturates. Small differences in NDVI then correspond to large differences in LAI.

    **B4 advantage** · Advantage: we know the true LAI of every simulated canopy and can simulate as many canopies (and as many different conditions) as we want, without field work.

    **B4 risk** · Risk: the simulation is a simplified world (e.g. homogeneous canopy, no clumping, no understory, perfect atmospheric correction). If real canopies differ from the simulated ones, the network can be wrong on real images. That is why SNAP has to be validated with field data.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    💬 **Part 1 · Look at the data**

    * **1.1** · Look at the maps. Are neighbouring pixels similar or random? Why could that matter when we test a model?
    * **1.2** · Which relationship looks more like a straight line: LAI vs. B8 or LAI vs. NDVI?
    * **1.3** · Was your prediction from question B3 right?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Solutions**

    **1.1** · Neighbouring pixels are very similar: LAI forms smooth patches (spatial autocorrelation). If test pixels lie right next to training pixels, the test is too easy. This becomes important in Part 6.

    **1.2** · LAI vs. B8 is roughly linear (with a lot of scatter, because NIR also depends on leaf angles, leaf structure and soil). LAI vs. NDVI is clearly curved.

    **1.3** · Yes: above NDVI ≈ 0.9, NDVI hardly changes while LAI still increases from about 3 to 7. NDVI saturates.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    💬 **Part 2 · Linear regression**

    * **2.3** · Look at the plot for NDVI. Why is a straight line a bad model here?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Solutions**

    **2.3** · NDVI saturates in dense canopies, so the relationship is curved. The line is too high in the middle and too low at high LAI. The errors follow a pattern, which tells us the model is too simple. Here NDVI (R² 0.40) is even worse than B8 alone (R² 0.50).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    💬 **Part 3 · A single neuron**

    * **3.2** · Does the neuron find the same w and b as the linear regression? Why?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Solutions**

    **3.2** · Yes (with a good learning rate). A single neuron with a linear activation computes exactly w·x + b, the same model as a linear regression, and it minimises the same loss (MSE). The regression formula finds the best line directly, the neuron finds it step by step.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    💬 **Part 4 · A small neural network**

    * **4.1** · In Part 4a: why can the network follow the curve, but the single neuron can't? What changes when you add more hidden neurons?
    * **4.3** · In Part 4b, look at the left plot (linear regression). Where does it make systematic errors? Does the network fix this?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Solutions**

    **4.1** · The hidden neurons have a nonlinear activation function. Each ReLU neuron adds a 'bend', and the output neuron adds them up to a curve. More hidden neurons give more bends, so the curve can follow the saturation better. With 1 hidden neuron the network can even be worse than the single neuron: one bend is not enough, and a ReLU neuron can switch off completely.

    **4.3** · The linear regression bends away from the 1:1 line at high LAI (it underestimates dense canopies, saturation) and predicts too high or even negative values for sparse pixels. The network follows the 1:1 line much better, because it can model the curved relationship (R² about 0.76 vs. 0.66).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    💬 **Part 5 · Overfitting**

    * **5.2** · What could you do against overfitting?
    * **5.3** · SNAP was trained on a very large number of PROSAIL simulations. How does this help against overfitting?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Solutions**

    **5.2** · Stop training where the validation loss is lowest (early stopping), use more training data, or use a smaller network. With 300 or 1000 training pixels the two curves stay much closer together.

    **5.3** · With a very large number of simulated canopies, covering many combinations of leaf, canopy and soil properties, a small network cannot memorise single samples. It has to learn the general relationship between reflectance and LAI.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    💬 **Part 6 (optional) · Random vs. spatial validation**

    * **6.2** · Which network wins with the random split, and which one with the spatial split? What could be the reason?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Solutions**

    **6.2** · Random split: the default network wins (0.76 vs. 0.72). Spatial split: the SNAP network is as good or better in all four regions (e.g. east 0.55 vs. 0.38). The large network adapts more closely to the training area, which pays off for twin pixels but not in a new region. The small network learns a simpler, more general relationship. (Caution: one landscape and one random start; the exact numbers can change, but the pattern is the point.)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    💬 **The big picture**

    * **F1** · Explain to a fellow student in three sentences how your mini SNAP processor works, from PROSAIL to the LAI map.
    * **F2** · In the lecture we asked: *is machine learning really "learning", or just "guessing"?* What do you think now?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    🔑 **Solutions**

    **F1** · Example: PROSAIL simulates the Sentinel-2 reflectance of many canopies with known LAI. A small neural network learns from these examples how to go from reflectance back to LAI, by repeatedly reducing its prediction error. The trained network is then applied to every pixel of a Sentinel-2 image, which gives an LAI map.

    **F2** · No single right answer. A good one: the model does make guesses, but educated ones. It measures how wrong it is (loss), improves step by step (gradient descent and backpropagation), and we check honestly whether its guesses also work on new data (validation). The last part is our job, not the model's.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ### Appendix · Behind the scenes

    The cell below draws all the schematic sketches you saw (the LAI layers, the straight line, the learning-rate valleys, …).
    You don't need it to understand the practical. It lives down here so that it does not get in the way. marimo doesn't mind where a cell sits: it figures out the right order by itself.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, HIGHLIGHT, MODEL, np, plt):
    # Behind the scenes: the code that draws the sketches in the explanations.
    #    Purely for decoration, nothing here is needed for the models. Curious? Have a look!
    from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle


    def flow(boxes, title="", height=2.3):
        """Draw a simple left-to-right flow diagram (used for the explanations only)."""
        n = len(boxes)
        fig, ax = plt.subplots(figsize=(11, height))
        ax.set_xlim(0, n * 3)
        ax.set_ylim(0, 2)
        ax.axis("off")
        for i, (head, text) in enumerate(boxes):
            x = i * 3 + 0.15
            ax.add_patch(FancyBboxPatch((x, 0.1), 2.4, 1.6, boxstyle="square,pad=0", fill=False, ec=MODEL, lw=1.2))
            ax.text(x + 1.2, 1.35, head, ha="center", va="center", fontsize=12, fontweight="bold", color=MODEL)
            ax.text(x + 1.2, 0.68, text, ha="center", va="center", fontsize=9.5, color="#222222")
            if i < n - 1:
                ax.annotate("", xy=(x + 2.85, 0.9), xytext=(x + 2.45, 0.9),
                            arrowprops=dict(arrowstyle="->", color="#595959", lw=1.4))
        if title:
            ax.set_title(title, fontsize=11, color="#595959", loc="left")
        return fig


    def lai_sketch():
        """Schematic: one square metre of ground with 1, 3 and 6 layers of leaves."""
        fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
        for ax, lai in zip(axes, [1, 3, 6]):
            ax.add_patch(Rectangle((0, 0), 1, 0.08, color="#8A6A2E"))
            for layer in range(lai):
                y = 0.18 + layer * 0.13
                for k in range(4):
                    ax.add_patch(Ellipse((0.14 + k * 0.24 + (layer % 2) * 0.06, y), 0.22, 0.07,
                                         color="#2E7D32", alpha=0.75))
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(0, 1.05)
            ax.axis("off")
            ax.set_title(f"LAI = {lai}", fontsize=12, color=MODEL, fontweight="bold")
            ax.text(0.5, -0.06, "1 m² of ground", ha="center", va="top", fontsize=9, color="#595959")
        fig.text(0.5, -0.08, "Schematic: each layer stands for 1 m² of leaves above 1 m² of ground", ha="center", fontsize=10, color="#595959")
        return fig


    def line_sketch():
        """Schematic: slope and intercept of a straight line, with both sets of names."""
        fig, ax = plt.subplots(figsize=(7.5, 4))
        x = np.linspace(-0.3, 4.3, 50)
        m, c = 0.8, 1.0
        ax.plot(x, m * x + c, color=MODEL, lw=3)
        ax.axhline(0, color="#BBBBBB", lw=0.8)
        ax.axvline(0, color="#BBBBBB", lw=0.8)
        # slope triangle
        ax.plot([2, 3, 3], [m * 2 + c, m * 2 + c, m * 3 + c], color=HIGHLIGHT, lw=2)
        ax.text(2.5, m * 2 + c - 0.25, "+1", ha="center", color=HIGHLIGHT, fontsize=11)
        ax.annotate("slope m = weight w\n(y grows by m when x grows by 1)", xy=(3.02, m * 2.5 + c), xytext=(3.4, 1.2),
                    fontsize=10, color=HIGHLIGHT, arrowprops=dict(arrowstyle="->", color=HIGHLIGHT))
        # intercept
        ax.plot(0, c, "o", color=DATA, ms=9)
        ax.annotate("intercept c = bias b\n(value of y at x = 0)", xy=(0, c), xytext=(0.5, 3.6),
                    fontsize=10, color=DATA, arrowprops=dict(arrowstyle="->", color=DATA))
        ax.text(1.0, 0.25, "school maths:  y = m · x + c\nregression / neuron:  ŷ = w · x + b", fontsize=11, color="#222222")
        ax.set_xlim(-0.5, 5.6)
        ax.set_ylim(-0.3, 4.6)
        ax.set_xlabel("x  (e.g. NIR reflectance)")
        ax.set_ylabel("y  (e.g. LAI)")
        ax.set_xticks([])
        ax.set_yticks([])
        return fig


    def lr_sketch():
        """Schematic: gradient descent on a loss curve with three learning rates."""
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
        loss = lambda w: (w - 3) ** 2 + 0.5
        grad = lambda w: 2 * (w - 3)
        ws = np.linspace(-0.5, 6.5, 200)
        for ax, lr, title in zip(axes, [0.05, 0.3, 0.97], ["too small: many tiny steps", "good: a few steps", "too large: jumps over the valley"]):
            ax.plot(ws, loss(ws), color=MODEL, lw=2)
            w = 0.0
            path = [w]
            for _ in range(12):
                w = w - lr * grad(w)
                path.append(w)
            path = np.array(path)
            ax.plot(path, loss(path), "-o", color=HIGHLIGHT, ms=4, lw=1)
            ax.set_title(title, fontsize=10, color=MODEL)
            ax.set_xlabel("weight w")
            ax.set_xticks([])
        axes[0].set_ylabel("loss")
        axes[0].set_yticks([])
        fig.text(0.5, -0.04, "Schematic: the same loss curve, 12 steps of gradient descent from the same start, three learning rates",
                 ha="center", fontsize=9, color="#595959")
        fig.tight_layout()
        return fig


    def activation_sketch():
        """The four activation functions from the lecture."""
        z = np.linspace(-4, 4, 200)
        funcs = [("none (linear)", z), ("sigmoid", 1 / (1 + np.exp(-z))), ("tanh", np.tanh(z)), ("ReLU", np.maximum(0, z))]
        fig, axes = plt.subplots(1, 4, figsize=(11, 2.6))
        for ax, (name, f) in zip(axes, funcs):
            ax.axhline(0, color="#DDDDDD", lw=0.8)
            ax.axvline(0, color="#DDDDDD", lw=0.8)
            ax.plot(z, f, color=MODEL, lw=2.5)
            ax.set_title(name, fontsize=11, color=MODEL)
            ax.set_xlabel("input z")
        axes[0].set_ylabel("output f(z)")
        fig.tight_layout()
        return fig


    def fit_sketch():
        """Schematic: under-, good and overfitting, as fitted curves and as learning curves."""
        rng = np.random.default_rng(3)
        x = np.linspace(0.04, 0.96, 14) + rng.uniform(-0.02, 0.02, 14)
        y = 1 + 3 * x ** 2 + rng.normal(0, 0.25, x.size)
        xs = np.linspace(0, 1, 200)
        fig, axes = plt.subplots(2, 3, figsize=(11, 6))
        titles = ["underfitting (too simple)", "good fit", "overfitting (memorises the noise)"]
        for ax, deg, title in zip(axes[0], [1, 2, 9], titles):
            coef = np.polyfit(x, y, deg)
            ax.scatter(x, y, color=DATA, s=18, zorder=3)
            ax.plot(xs, np.clip(np.polyval(coef, xs), -1, 6), color=MODEL, lw=2)
            ax.set_ylim(0, 5.5)
            ax.set_title(title, fontsize=10, color=MODEL)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[0][0].set_ylabel("LAI")
        ep = np.linspace(1, 100, 200)
        curves = [
            (1.6 + 1.5 * np.exp(-ep / 8), 1.7 + 1.5 * np.exp(-ep / 8)),            # both stay high
            (0.35 + 2.5 * np.exp(-ep / 10), 0.45 + 2.5 * np.exp(-ep / 10)),        # both low, close
            (0.02 + 2.8 * np.exp(-ep / 10), 0.6 + 2.5 * np.exp(-ep / 7) + 0.012 * ep),  # gap grows
        ]
        for ax, (tr, va) in zip(axes[1], curves):
            ax.plot(ep, tr, color=MODEL, lw=2, label="training loss")
            ax.plot(ep, va, color=HIGHLIGHT, lw=2, label="validation loss")
            ax.set_ylim(0, 3.2)
            ax.set_xlabel("epoch")
            ax.set_xticks([])
            ax.set_yticks([])
        axes[1][0].set_ylabel("loss")
        axes[1][0].legend(frameon=False, fontsize=9)
        fig.text(0.5, -0.01, "Schematic with made-up data. Top: the fitted model. Bottom: what the learning curves typically look like.",
                 ha="center", fontsize=9, color="#595959")
        fig.tight_layout()
        return fig
    return activation_sketch, fit_sketch, flow, lai_sketch, line_sketch, lr_sketch


if __name__ == "__main__":
    app.run()
