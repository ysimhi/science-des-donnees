"""Regenerates the figures shown in the README, from the course data files.

    python make_readme_figures.py

Expects poi-paris.csv, arrondissements.csv and advertising.csv in the same
folder (not redistributed in this repository).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, GREY = "#1f4e79", "#d1711c", "#8a8a8a"
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})

poi = pd.read_csv("poi-paris.csv")
arr = pd.read_csv("arrondissements.csv", sep=",")
arr["bords"] = arr["bords"].apply(eval)
pub = pd.read_csv("advertising.csv")


def draw_districts(ax):
    for bords in arr["bords"]:
        b = np.array(bords)
        ax.plot(b[:, 0], b[:, 1], color="black", lw=0.6)


def kmeans(data, k, seed=0, n_iter=30):
    rng = np.random.default_rng(seed)
    centres = data[rng.choice(len(data), k, replace=False)]
    for _ in range(n_iter):
        d = ((data[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        lab = d.argmin(axis=1)
        centres = np.array([data[lab == i].mean(axis=0) if (lab == i).any()
                            else centres[i] for i in range(k)])
    return lab, centres


def fig_clustering(path, k=3):
    xy = poi[["longitude", "latitude"]].to_numpy()
    lab, centres = kmeans(xy, k)
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, colour in enumerate([BLUE, ORANGE, "#7aa6c2"][:k]):
        ax.scatter(xy[lab == i, 0], xy[lab == i, 1], s=0.4, color=colour,
                   label=f"cluster {i + 1}")
    draw_districts(ax)
    ax.scatter(centres[:, 0], centres[:, 1], marker="*", s=180, color="black",
               zorder=5)
    ax.set_title("k-means on 10,000 Paris points of interest (k = 3)")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.legend(fontsize=7, markerscale=10, loc="lower left", framealpha=0.9,
              edgecolor="white")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_regression(path):
    tv, sales = pub["TV"].to_numpy(), pub["Sales"].to_numpy()
    b1 = np.cov(tv, sales, bias=True)[0, 1] / tv.var()
    b0 = sales.mean() - b1 * tv.mean()
    pred = b0 + b1 * tv
    r2 = 1 - ((sales - pred) ** 2).sum() / ((sales - sales.mean()) ** 2).sum()
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.scatter(tv, sales, s=12, color=BLUE, alpha=0.75, label="observations")
    xs = np.linspace(tv.min(), tv.max(), 2)
    ax.plot(xs, b0 + b1 * xs, color=ORANGE, lw=2,
            label=f"least squares fit, $R^2$ = {r2:.2f}")
    ax.set_xlabel("TV advertising budget")
    ax.set_ylabel("sales")
    ax.set_title("Least squares, derived and coded from the normal equations")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_density(path, n=20):
    bars = poi[(poi["bar"] == 1) & (poi["restaurant"] == 0) & (poi["note"] > 0)]
    rest = poi[(poi["restaurant"] == 1) & (poi["bar"] == 0) & (poi["note"] > 0)]
    h_b, lo, la = np.histogram2d(bars["longitude"], bars["latitude"], bins=n)
    h_r, _, _ = np.histogram2d(rest["longitude"], rest["latitude"], bins=[lo, la])
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, h, title in zip(axs, [h_b, h_r],
                            [f"bars ({len(bars)})", f"restaurants ({len(rest)})"]):
        im = ax.imshow(h.T, origin="lower", aspect="auto", cmap="magma",
                       extent=[lo[0], lo[-1], la[0], la[-1]])
        ax.set_title(title)
        ax.set_xlabel("longitude")
        fig.colorbar(im, ax=ax)
    axs[0].set_ylabel("latitude")
    fig.suptitle("2D histograms: bars cluster, restaurants spread out", y=1.02)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_convergence(path):
    f = lambda x: x ** 3 - 2 * x - 5
    df = lambda x: 3 * x ** 2 - 2
    eps = np.logspace(-1, -12, 12)
    bis, new = [], []
    for e in eps:
        a, b, n = 2.0, 3.0, 0
        while b - a > e:
            m = (a + b) / 2
            a, b = (a, m) if f(a) * f(m) <= 0 else (m, b)
            n += 1
        bis.append(n)
        x, n = 2.0, 0
        while abs(f(x)) > e:
            x -= f(x) / df(x)
            n += 1
        new.append(n)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.semilogx(eps, bis, "o-", color=BLUE, lw=2, ms=4, label="bisection")
    ax.semilogx(eps, new, "s-", color=ORANGE, lw=2, ms=4, label="Newton")
    ax.invert_xaxis()
    ax.set_xlabel("required precision")
    ax.set_ylabel("number of iterations")
    ax.set_title("Linear versus quadratic convergence")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    fig_clustering("01_kmeans_paris.png")
    fig_regression("02_least_squares.png")
    fig_density("03_bars_restaurants.png")
    fig_convergence("04_convergence.png")
    print("figures written")
