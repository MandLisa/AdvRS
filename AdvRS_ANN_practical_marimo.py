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
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Practical: from regression to a neural network")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Practical: from regression to a neural network
    ### Advanced Remote Sensing · Introduction to Deep Learning

    In the lecture we built a neural network step by step, starting from a simple linear regression.
    Today you do the same thing in code, with the same example: **estimating leaf area index (LAI) from Sentinel-2 reflectance.**

    | Part | What you do | Time |
    |---|---|---|
    | 0 | Setup and load the data | 5 min |
    | 1 | Look at the data | 10 min |
    | 2 | Linear regression: one band, then many bands | 15 min |
    | 3 | The same regression as a single neuron | 15 min |
    | 4 | A small neural network | 20 min |
    | 5 | Overfitting | 10 min |
    | 6 | Random vs. spatial validation | 15 min |

    **How to work with this notebook**

    * This is a **marimo** notebook. It is *reactive*: when you change a setting, every cell that depends on it runs again by itself. You don't need to re-run anything.
    * ✏️ marks a **task**: move a slider or pick an option, and watch what happens to the results below it.
    * 💬 marks a **question**: think about it or discuss it with your neighbour. Click *Show answer* to check.
    * You don't need to write code. But do read the code: it shows exactly what the model does.
    * If something breaks: reload the page.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 0 · Setup

    First we load the Python packages we need.
    """)
    return


@app.cell
def _():
    import io
    import os

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.linear_model import LinearRegression
    from torch import nn

    # colours from the lecture slides
    DATA, MODEL, HIGHLIGHT = "#1F6F8B", "#50164A", "#B8924A"
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


    def show(fig):
        """Turn a matplotlib figure into notebook output (and free its memory)."""
        out = mo.as_html(fig)
        plt.close(fig)
        return out
    return (
        DATA,
        HIGHLIGHT,
        LinearRegression,
        MODEL,
        io,
        mo,
        nn,
        np,
        os,
        pd,
        plt,
        show,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now we load the data. It is a CSV file with one row per pixel.

    * If the file `lai_s2_landscape.csv` is in the same folder as this notebook, it is loaded automatically.
    * If your lecturer gave you a link, paste it into `DATA_URL` in the cell below.
    * Otherwise, use the upload button.
    """)
    return


@app.cell
def _(mo, os):
    DATA_URL = ""  # paste the link to the CSV file here (optional)
    FILE = "lai_s2_landscape.csv"

    upload = mo.ui.file(filetypes=[".csv"], label="Upload lai_s2_landscape.csv")
    upload if not (os.path.exists(FILE) or DATA_URL) else None
    return DATA_URL, FILE, upload


@app.cell
def _(DATA_URL, FILE, io, mo, os, pd, upload):
    if os.path.exists(FILE):
        df = pd.read_csv(FILE)
    elif DATA_URL:
        df = pd.read_csv(DATA_URL)
    elif upload.value:
        df = pd.read_csv(io.BytesIO(upload.contents()))
    else:
        df = None

    mo.stop(df is None, mo.md("⬆️ **Upload the CSV file above to start.**"))
    mo.vstack([mo.md(f"**{len(df)} pixels loaded**"), df.head()])
    return (df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **What is in the table?**

    * `x`, `y`: position of the pixel in our study area (a grid of 120 × 120 pixels, 20 m each).
    * `B2` … `B12`: Sentinel-2 surface reflectance in 10 bands (B4 = red, B5 = red edge, B8 = NIR, B11 = SWIR, …).
    * `NDVI`: computed from B8 and B4.
    * `LAI`: the leaf area index we want to predict (m² of leaves per m² of ground).

    The data are **simulated** with the radiative transfer model PROSAIL, just like in the lecture.
    Leaf, canopy and soil properties change smoothly across the study area, so neighbouring pixels are similar, as in a real image.
    Think of the LAI values as field measurements we have for these 1500 pixels.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 1 · Look at the data  ⏱ ~10 min

    Always look at your data before you model it. First: where are the pixels, and how does LAI change across the area?
    """)
    return


@app.cell
def _(df, plt, show):
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for _ax, _col in zip(_axes, ["LAI", "NDVI"]):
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


@app.cell
def _(DATA, df, plt, show):
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4))
    for _ax, _col in zip(_axes, ["B8", "NDVI"]):
        _ax.scatter(df[_col], df.LAI, s=6, alpha=0.5, color=DATA)
        _ax.set_xlabel(_col)
        _ax.set_ylabel("LAI")
    _axes[0].set_title("LAI vs. NIR reflectance (B8)")
    _axes[1].set_title("LAI vs. NDVI")
    _fig.tight_layout()
    show(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack([
        mo.md(r"""
    💬 **Questions**

    1. Look at the maps. Are neighbouring pixels similar or random? Why could that matter later?
    2. Which relationship looks more like a straight line: LAI vs. B8 or LAI vs. NDVI?
    """),
        mo.accordion({"Show answer": mo.md(r"""
    1. Neighbouring pixels are very similar: LAI forms smooth patches. This is called *spatial autocorrelation*. It will matter in Part 6, when we test our models.
    2. LAI vs. B8 is roughly linear (with a lot of scatter). LAI vs. NDVI is clearly curved: NDVI saturates at high LAI. A straight line will not work well there.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 2 · Linear regression  ⏱ ~15 min

    We start with what you know: a straight line, $\hat{y} = w \cdot x + b$.

    But first we put some pixels aside. We **train** the model on 70 % of the pixels and **test** it on the other 30 %, which the model never sees during training.
    For now we pick the test pixels at random. (We will question this choice in Part 6.)
    """)
    return


@app.cell
def _(df, mo, np):
    _rng = np.random.default_rng(0)
    is_test = _rng.random(len(df)) < 0.3  # 30 % of the pixels, chosen at random
    train, test = df[~is_test], df[is_test]
    all_bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]


    def evaluate(y_true, y_pred):
        """RMSE and R² of a prediction."""
        y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
        rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
        r2 = 1 - np.sum((y_pred - y_true) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
        return rmse, r2


    def results_table(rows):
        """rows: list of (label, rmse, r2) → a small table for the notebook."""
        lines = ["| model | RMSE | R² |", "|---|---|---|"]
        lines += [f"| {label} | {rmse:.2f} | {r2:.2f} |" for label, rmse, r2 in rows]
        return mo.md("\n".join(lines))


    mo.md(f"training pixels: **{len(train)}**, test pixels: **{len(test)}**")
    return all_bands, evaluate, is_test, results_table, test, train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **RMSE** (root mean squared error) is the typical size of the error, in LAI units. Smaller is better.
    **R²** says how much of the variation in LAI the model explains. 1 is perfect, 0 is useless.

    Now we fit a line. ✏️ Pick the input band(s):
    """)
    return


@app.cell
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
def _(
    DATA,
    LinearRegression,
    MODEL,
    bands_choice,
    df,
    evaluate,
    mo,
    np,
    pd,
    plt,
    results_table,
    show,
    test,
    train,
):
    bands = bands_choice.value  # the input band(s), chosen with the buttons above

    linreg = LinearRegression().fit(train[bands], train.LAI)
    _rmse, _r2 = evaluate(test.LAI, linreg.predict(test[bands]))

    _text = mo.md(
        f"weights w: `{np.round(linreg.coef_, 2)}`, bias b: `{linreg.intercept_:.2f}`"
    )
    _out = [_text, results_table([(f"linear regression {bands}", _rmse, _r2)])]

    if len(bands) == 1:  # we can only draw a line for one input band
        _xs = np.linspace(df[bands[0]].min(), df[bands[0]].max(), 50)
        _fig, _ax = plt.subplots(figsize=(6.5, 4))
        _ax.scatter(train[bands[0]], train.LAI, s=6, alpha=0.4, color=DATA, label="training pixels")
        _ax.plot(_xs, linreg.predict(pd.DataFrame({bands[0]: _xs})), color=MODEL, lw=3, label="regression line")
        _ax.set_xlabel(bands[0])
        _ax.set_ylabel("LAI")
        _ax.legend()
        _out.append(show(_fig))

    mo.vstack(_out)
    return


@app.cell(hide_code=True)
def _(LinearRegression, band_sets, evaluate, mo, results_table, test, train):
    _rows = []
    for _name, _b in band_sets.items():
        _m = LinearRegression().fit(train[_b], train.LAI)
        _rows.append((_name, *evaluate(test.LAI, _m.predict(test[_b]))))

    mo.vstack([
        mo.md(r"""
    ✏️ **Task 2.1** · Try all four input settings above. Note the test R² for each one (on paper, or in your head):

    | Input bands | R² (test) |
    |---|---|
    | B8 | |
    | NDVI | |
    | B4, B5, B8, B11 | |
    | all 10 bands | |

    💬 **Questions**

    1. Does it help to add more bands?
    2. Look at the plot for NDVI. Why is a straight line a bad model here?
    """),
        mo.accordion({
            "Check your table": results_table(_rows),
            "Show answer": mo.md(r"""
    1. Yes. More bands carry more information, so R² goes up. Each band gets its own weight: this is multiple linear regression, a weighted sum of the bands.
    2. NDVI saturates in dense canopies: at high LAI, NDVI hardly changes any more. The line is too high in the middle and too low at the end. The errors follow a pattern, which tells us the model is too simple.
    """),
        }),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 3 · The same regression as a single neuron  ⏱ ~15 min

    Remember the lecture: a linear regression **is** an artificial neuron without (or with a linear) activation function.
    Let's prove it. We build one neuron in PyTorch and train it with gradient descent.

    **Two small preparations:**

    1. PyTorch works with *tensors* instead of tables. A tensor is just an array of numbers.
    2. We **standardise** each input: subtract the mean, divide by the standard deviation. Then all inputs have a similar range, and gradient descent works much better.
       We compute mean and standard deviation on the training pixels only.
    """)
    return


@app.cell
def _(torch):
    def to_tensors(train, test, bands):
        """Standardise the input bands and convert everything to PyTorch tensors."""
        mean, std = train[bands].mean(), train[bands].std()
        X_train = torch.tensor(((train[bands] - mean) / std).values, dtype=torch.float32)
        X_test = torch.tensor(((test[bands] - mean) / std).values, dtype=torch.float32)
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

    ✏️ Pick a learning rate:
    """)
    return


@app.cell
def _(mo):
    lr_choice = mo.ui.radio(
        options={"0.001": 0.001, "0.1": 0.1, "0.9": 0.9, "1.1": 1.1},
        value="0.1",
        label="**Learning rate**",
        inline=True,
    )
    lr_choice
    return (lr_choice,)


@app.cell
def _(
    LinearRegression,
    MODEL,
    lr_choice,
    mo,
    nn,
    plt,
    show,
    test,
    to_tensors,
    torch,
    train,
):
    learning_rate = lr_choice.value  # chosen with the buttons above
    epochs = 50

    _X_train, _y_train, _X_test, _y_test = to_tensors(train, test, ["B8"])

    torch.manual_seed(0)
    neuron = nn.Linear(1, 1)  # w and b start with random values
    _optimizer = torch.optim.SGD(neuron.parameters(), lr=learning_rate)
    _loss_fn = nn.MSELoss()

    _losses = []
    for _epoch in range(epochs):
        _y_pred = neuron(_X_train)  # 1. predict
        _loss = _loss_fn(_y_pred, _y_train)  # 2. measure the error
        _optimizer.zero_grad()
        _loss.backward()  # 3. backpropagation: find the blame
        _optimizer.step()  # 4. adjust the weights
        _losses.append(_loss.item())

    _w, _b = neuron.weight.item(), neuron.bias.item()

    # the same line, found directly by linear regression
    _check = LinearRegression().fit(_X_train.numpy(), _y_train.numpy())

    _fig, _ax = plt.subplots(figsize=(6.5, 3.8))
    _ax.plot(_losses, color=MODEL, lw=2)
    _ax.set_xlabel("epoch")
    _ax.set_ylabel("training loss (MSE)")
    _ax.set_title(f"learning rate = {learning_rate}")
    _ax.set_yscale("log")

    mo.vstack([
        show(_fig),
        mo.md(f"""
    | | w | b |
    |---|---|---|
    | linear regression | {_check.coef_[0][0]:.3f} | {_check.intercept_[0]:.3f} |
    | single neuron after {epochs} epochs | {_w:.3f} | {_b:.3f} |

    training loss after {epochs} epochs: **{_losses[-1]:.3f}**
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack([
        mo.md(r"""
    ✏️ **Task 3.1** · Try all four learning rates: `0.001`, `0.1`, `0.9` and `1.1`. What happens to the loss curve and to w and b?

    💬 **Questions**

    1. Does the neuron find the same w and b as the linear regression?
    2. Describe what happens with a very small and with a too large learning rate.
    """),
        mo.accordion({"Show answer": mo.md(r"""
    1. Yes (with a good learning rate). A single neuron without activation function is exactly a linear regression. The regression formula finds the best line directly, the neuron finds it step by step.
    2. **0.001**: the steps are tiny. After 50 epochs the loss has barely moved and w, b are still far off. **0.1**: the loss drops quickly and flattens: we reached the minimum. **0.9**: the weights jump back and forth over the valley, but still arrive. **1.1**: the steps are so big that the loss grows instead of shrinking. Training *diverges*.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 4 · A small neural network  ⏱ ~20 min

    Now we add a **hidden layer**. To keep things readable we use helper functions:

    * `make_network(...)` builds a network with hidden layers of your chosen size and activation function.
    * `train_model(...)` runs the same learning loop as in Part 3 and records the loss on the training and the test pixels.

    Instead of plain gradient descent we use **Adam**. Adam is a smarter version of gradient descent that adjusts the step size by itself. It is the standard choice for neural networks.
    """)
    return


@app.cell
def _(HIGHLIGHT, MODEL, nn, plt, torch):
    def make_network(n_inputs, hidden=16, layers=1, activation="relu"):
        """Input → `layers` hidden layers with `hidden` neurons each → 1 output (LAI)."""
        act = {"relu": nn.ReLU, "tanh": nn.Tanh, None: nn.Identity}[activation]
        parts, size = [], n_inputs
        for _ in range(layers):
            parts += [nn.Linear(size, hidden), act()]
            size = hidden
        parts.append(nn.Linear(size, 1))  # output neuron: linear, so it can give any LAI value
        return nn.Sequential(*parts)


    def train_model(model, X_train, y_train, X_val, y_val, learning_rate=0.01, epochs=500):
        """The learning loop from Part 3. Returns training and validation loss per epoch."""
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        loss_fn = nn.MSELoss()
        history = {"train": [], "val": []}
        for epoch in range(epochs):
            model.train()
            loss = loss_fn(model(X_train), y_train)  # 1 + 2: predict and measure the error
            optimizer.zero_grad()
            loss.backward()  # 3: backpropagation
            optimizer.step()  # 4: adjust
            model.eval()
            with torch.no_grad():
                history["train"].append(loss.item())
                history["val"].append(loss_fn(model(X_val), y_val).item())
        return history


    def plot_history(history, title="", log=True, ylim=None, mark_epoch=None):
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
        model.eval()
        with torch.no_grad():
            return model(X).numpy().ravel()
    return make_network, plot_history, predict, train_model


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4a · Can a network bend the line?

    We use NDVI as the only input, because then we can draw the result as a curve.
    We compare one neuron (= linear regression) with a network that has one hidden layer.

    ✏️ Change the number of hidden neurons and the activation function:
    """)
    return


@app.cell
def _(mo):
    hidden_4a = mo.ui.slider(steps=[1, 2, 4, 16, 64], value=16, label="**Hidden neurons**", show_value=True)
    activation_4a = mo.ui.radio(
        options={"ReLU": "relu", "tanh": "tanh", "none": None},
        value="ReLU",
        label="**Activation function**",
        inline=True,
    )
    mo.hstack([hidden_4a, activation_4a], justify="start", gap=3)
    return activation_4a, hidden_4a


@app.cell
def _(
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
    hidden_neurons = hidden_4a.value  # chosen with the slider above
    activation = activation_4a.value  # chosen with the buttons above

    _X_train, _y_train, _X_test, _y_test = to_tensors(train, test, ["NDVI"])

    torch.manual_seed(0)
    _single = make_network(1, layers=0)  # just one output neuron
    train_model(_single, _X_train, _y_train, _X_test, _y_test)
    torch.manual_seed(0)
    _net = make_network(1, hidden=hidden_neurons, activation=activation)
    train_model(_net, _X_train, _y_train, _X_test, _y_test)

    # draw both models as curves over NDVI
    _ndvi = np.linspace(df.NDVI.min(), df.NDVI.max(), 200)
    _ndvi_std = torch.tensor(((_ndvi - train.NDVI.mean()) / train.NDVI.std())[:, None], dtype=torch.float32)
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
    mo.vstack([
        mo.md(r"""
    ✏️ **Task 4.1** · Change the number of hidden neurons (1, 2, 4, 16, 64). How does the curve change?

    ✏️ **Task 4.2** · Set 16 hidden neurons and activation *none*. What happens? Then try *tanh*.

    💬 **Questions**

    1. Why can the network follow the curve, but the single neuron can't?
    2. What happens without an activation function? Why?
    """),
        mo.accordion({"Show answer": mo.md(r"""
    1. The hidden neurons have a nonlinear activation function. Each ReLU neuron adds a "bend", and the output neuron adds them up to a curve. More hidden neurons give more bends, so the curve can follow the saturation better. With 2 or 4 hidden neurons you can often see the individual bends. With only 1 hidden neuron the network can even be worse than the single neuron: one bend is not enough, and a ReLU neuron can switch off completely.
    2. Without activation functions the network gives a straight line again, exactly like the single neuron. Two linear steps in a row are just one linear step. No matter how many neurons, a network without activation functions is a linear regression.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4b · All bands as input

    Now we use all 10 bands, just like the linear regression at the end of Part 2. Does the network beat the linear regression?

    ✏️ Change the settings of the network:
    """)
    return


@app.cell
def _(mo):
    hidden_4b = mo.ui.slider(steps=[2, 4, 8, 16, 32, 64, 128], value=32, label="**Hidden neurons per layer**", show_value=True)
    layers_4b = mo.ui.slider(1, 3, value=2, label="**Hidden layers**", show_value=True)
    lr_4b = mo.ui.radio(
        options={"0.0001": 0.0001, "0.001": 0.001, "0.01": 0.01, "0.1": 0.1},
        value="0.01",
        label="**Learning rate**",
        inline=True,
    )
    epochs_4b = mo.ui.slider(steps=[50, 100, 250, 500, 1000, 2000], value=500, label="**Epochs**", show_value=True)
    mo.vstack([mo.hstack([hidden_4b, layers_4b], justify="start", gap=3), mo.hstack([lr_4b, epochs_4b], justify="start", gap=3)])
    return epochs_4b, hidden_4b, layers_4b, lr_4b


@app.cell
def _(
    DATA,
    LinearRegression,
    all_bands,
    epochs_4b,
    evaluate,
    hidden_4b,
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
    _X_train, _y_train, _X_test, _y_test = to_tensors(train, test, all_bands)

    torch.manual_seed(0)
    _net = make_network(len(all_bands), hidden=hidden_4b.value, layers=layers_4b.value)
    _history = train_model(_net, _X_train, _y_train, _X_test, _y_test, lr_4b.value, epochs_4b.value)

    _linreg_all = LinearRegression().fit(train[all_bands], train.LAI)
    _pred_lin = _linreg_all.predict(test[all_bands])
    _pred_net = predict(_net, _X_test)

    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for _ax, _pred, _name in zip(_axes, [_pred_lin, _pred_net], ["linear regression", "neural network"]):
        _ax.scatter(test.LAI, _pred, s=6, alpha=0.5, color=DATA)
        _ax.plot([0, 7], [0, 7], "--", color="grey")
        _ax.set_xlabel("true LAI")
        _ax.set_title(_name)
    _axes[0].set_ylabel("predicted LAI")
    _fig.tight_layout()

    mo.vstack([
        mo.hstack([
            show(plot_history(_history, f"{layers_4b.value} hidden layer(s) with {hidden_4b.value} neurons")),
            results_table([
                ("linear regression, 10 bands", *evaluate(test.LAI, _pred_lin)),
                ("neural network, 10 bands", *evaluate(_y_test, _pred_net)),
            ]),
        ], align="center"),
        show(_fig),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack([
        mo.md(r"""
    ✏️ **Task 4.3** · Play with the settings: more or fewer hidden neurons, 1 or 3 layers, a learning rate of `0.1` or `0.0001`, more epochs.
    Can you beat the default R²? Which setting makes things worse?

    💬 **Questions**

    1. Look at the left plot (linear regression). Where does it make systematic errors? Does the network fix this?
    2. Is the network always better than the linear regression?
    """),
        mo.accordion({"Show answer": mo.md(r"""
    1. The linear regression bends away from the 1:1 line at high LAI (saturation) and predicts negative LAI for some sparse pixels. The network follows the 1:1 line much better, because it can model the curved relationship.
    2. No. With bad settings (e.g. a far too high or too low learning rate, or too few epochs) the network can be worse. And a better result on *these* test pixels does not yet mean it works everywhere. See Part 6.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 5 · Overfitting  ⏱ ~10 min

    What happens if we have **very few** training pixels but a **big** network?
    We train a network with 64 hidden neurons on only 25 pixels. That network has 385 weights and biases, far more than 25 pixels can pin down.
    We use the test pixels for **validation**.

    ✏️ Change the number of training pixels:
    """)
    return


@app.cell
def _(mo):
    n_train_choice = mo.ui.slider(steps=[25, 50, 100, 300, 1000], value=25, label="**Training pixels**", show_value=True)
    n_train_choice
    return (n_train_choice,)


@app.cell
def _(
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
    n_train_pixels = n_train_choice.value  # chosen with the slider above
    four_bands = ["B4", "B5", "B8", "B11"]

    _small_train = train.sample(n_train_pixels, random_state=1)
    _X_small, _y_small, _X_val, _y_val = to_tensors(_small_train, test, four_bands)

    torch.manual_seed(0)
    _big_net = make_network(len(four_bands), hidden=64, layers=1, activation="tanh")
    _history = train_model(_big_net, _X_small, _y_small, _X_val, _y_val, learning_rate=0.01, epochs=1000)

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
    mo.vstack([
        mo.md(r"""
    ✏️ **Task 5.1** · Change the number of training pixels. How do the two curves change?

    💬 **Questions**

    1. How can you see in the plot that the network is overfitting?
    2. What could you do against it?
    """),
        mo.accordion({"Show answer": mo.md(r"""
    1. The training loss keeps going down (almost to zero), but the validation loss reaches its lowest point early (dashed line) and then goes up again. The network memorises its few training pixels instead of learning the general relationship.
    2. Stop training where the validation loss is lowest (*early stopping*), use more training data, or a smaller network. With 300 or 1000 training pixels the two curves stay much closer together.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 6 · Random vs. spatial validation  ⏱ ~15 min

    So far we picked the test pixels at random. But in Part 1 we saw that **neighbouring pixels are very similar**.
    With a random split, almost every test pixel has a "twin" right next to it in the training data.
    Is our test then really honest?

    Let's compare two ways to split the data:

    * **Random split:** 30 % of the pixels, picked at random (as before).
    * **Spatial split:** all pixels in one part of the study area. The model never sees this region during training.

    We train **the same network** (2 hidden layers with 32 neurons) on both splits and compare the test results.

    ✏️ Pick the test region for the spatial split:
    """)
    return


@app.cell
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


@app.cell
def _(DATA, HIGHLIGHT, df, is_test, plt, region_choice, show):
    test_region = {
        "east": df.x >= 84,
        "west": df.x < 36,
        "north": df.y >= 84,
        "south": df.y < 36,
    }[region_choice.value]

    splits = {"random split": is_test, "spatial split": test_region}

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
    show(_fig)
    return (splits,)


@app.cell
def _(
    DATA,
    HIGHLIGHT,
    all_bands,
    df,
    evaluate,
    make_network,
    mo,
    plt,
    predict,
    results_table,
    show,
    splits,
    to_tensors,
    torch,
    train_model,
):
    _rows = []
    for _name, _mask in splits.items():
        _X_tr, _y_tr, _X_te, _y_te = to_tensors(df[~_mask], df[_mask], all_bands)
        torch.manual_seed(0)
        _model = make_network(len(all_bands), hidden=32, layers=2)
        train_model(_model, _X_tr, _y_tr, _X_te, _y_te, learning_rate=0.01, epochs=500)
        _rows.append((_name, *evaluate(_y_te, predict(_model, _X_te))))

    _fig, _ax = plt.subplots(figsize=(5, 3.5))
    _ax.bar([r[0] for r in _rows], [max(r[2], 0) for r in _rows], color=[DATA, HIGHLIGHT], width=0.5)
    _ax.set_ylabel("R² on the test pixels")
    _ax.set_ylim(0, 1)

    mo.hstack([show(_fig), results_table(_rows)], align="center", justify="start", gap=2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack([
        mo.md(r"""
    ✏️ **Task 6.1** · Try the other test regions. The maps and the results update by themselves.

    💬 **Questions**

    1. Why is the result so different, although we used the same network and the same data?
    2. You want to make an LAI map for a whole region, including areas without field data. Which number would you report, and why?
    3. Can you think of a similar problem with **time** instead of space?
    """),
        mo.accordion({"Show answer": mo.md(r"""
    1. With the random split, test pixels have very similar neighbours in the training data. The model only needs to "recognise" a place it has already seen. With the spatial split, the test region is new: soil and leaf properties are a bit different there, so the model has to generalise. That is much harder, and the random split hides this.
    2. The spatial result. It tells you how well the model works in places it has not seen, and that is exactly what a map of a whole region needs. The random split would make the model look better than it is.
    3. Yes: if you train on images from 2023 and test on other pixels from 2023, the test is too optimistic for a map of 2025. To check how well a model works for a new year, test it on a year it has not seen.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack([
        mo.md(r"""
    ## Wrap-up

    Today you have

    * fitted a **linear regression** and seen that it is the same as a **single neuron**,
    * trained the neuron with **gradient descent** and seen what the **learning rate** does,
    * added a **hidden layer** and seen why we need **activation functions**,
    * watched a network **overfit**, and
    * found out that the way you **test** a model can change the result a lot.

    💬 **Final question** · In the lecture we asked: *is machine learning really "learning", or just "guessing"?* What do you think now?
    """),
        mo.accordion({"Show answer": mo.md(r"""
    There is no single right answer. But a good one goes like this: the model does make guesses, but they are *educated* guesses. It measures how wrong it is (loss), improves step by step (gradient descent and backpropagation), and we check honestly whether its guesses also work on new data (validation). The last part is our job, not the model's.
    """)}),
        mo.md(r"""
    **Next week:** so far, every pixel was handled on its own. But a pixel's neighbours tell us a lot, as you saw in Part 6.
    Convolutional neural networks use exactly this spatial context.
    """),
    ])
    return


if __name__ == "__main__":
    app.run()
