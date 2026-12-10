"""Draw fitted Iris classifiers using raw feature coordinates in centimeters."""
import numpy as np
from matplotlib.colors import Normalize

SPECIES = ("setosa", "versicolor", "virginica")
COLORS = ("#2369a0", "#ac511a", "#69429b")
PASTELS = ("#c9e5f6", "#ffe1bf", "#e6d7f5")
LEVELS = np.linspace(0, 1, 11)
LABELS_3D = ("Sepal width (cm)", "Petal length (cm)", "Petal width (cm)")


def plot_regions(ax, xx, yy, region, X, y):
    ax.contourf(xx, yy, region, levels=np.arange(4) - 0.5, colors=PASTELS)
    for label, (name, color) in enumerate(zip(SPECIES, COLORS)):
        ax.scatter(*X[y == label].T, c=color, label=name, s=16,
                   edgecolors="white", linewidths=0.45)
    ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)",
           xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()))
    ax.legend(loc="upper left", fontsize="small")


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    for index, (ax, name) in enumerate(zip(axes, class_names)):
        layer = ax.contourf(xx, yy, probabilities[..., index], levels=LEVELS,
                            cmap="viridis", vmin=0, vmax=1)
        ax.set(title=name, xlabel="Petal length (cm)",
               xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()))
    axes[0].set_ylabel("Petal width (cm)")
    axes[0].figure.colorbar(layer, ax=list(axes), ticks=np.linspace(0, 1, 6),
                            label="Predicted probability", shrink=0.8)


def _configure_3d(ax, X):
    lower = X.min(axis=0)
    upper = X.max(axis=0)
    margin = 0.05 * (upper - lower)
    limits = list(zip(lower - margin, upper + margin))
    ax.set(xlabel=LABELS_3D[0], ylabel=LABELS_3D[1], zlabel=LABELS_3D[2],
           xlim=limits[0], ylim=limits[1], zlim=limits[2])
    ax.view_init(elev=22, azim=-64)
    return limits


def plot_boundary_3d(ax, model, X, y):
    limits = _configure_3d(ax, X)
    weights = model.coef_[0]
    # Solve along the strongest coefficient to avoid division by a tiny value.
    solved = int(np.argmax(np.abs(weights)))
    if weights[solved] == 0:
        ax.set_title("Constant score: no unique decision plane")
    else:
        first, second = [dim for dim in range(3) if dim != solved]
        coordinates = [None] * 3
        coordinates[first], coordinates[second] = np.meshgrid(
            np.linspace(*limits[first], 100), np.linspace(*limits[second], 100))
        surface = -(weights[first] * coordinates[first] +
                    weights[second] * coordinates[second] +
                    model.intercept_[0]) / weights[solved]
        lo, hi = limits[solved]
        coordinates[solved] = np.where((surface >= lo) & (surface <= hi),
                                       surface, np.nan)
        ax.plot_surface(*coordinates, color="#8194a7", alpha=0.35,
                        rcount=100, ccount=100, linewidth=0)
        ax.set_title("Decision plane · P(virginica) = 0.5")
    for label in (1, 2):
        ax.scatter(*X[y == label].T, color=COLORS[label], marker=("o", "^")[label - 1],
                   s=24, label=SPECIES[label], depthshade=False)
    ax.legend(loc="upper left")


def plot_probability_3d(ax, model, X, y):
    limits = _configure_3d(ax, X)
    grid = np.meshgrid(*(np.linspace(*lim, count)
                         for lim, count in zip(limits, (11, 15, 11))),
                       indexing="ij")
    probes = np.column_stack([coordinate.ravel() for coordinate in grid])
    column = np.flatnonzero(model.classes_ == 2).item()
    probabilities = model.predict_proba(probes)[:, column]
    points = ax.scatter(*probes.T, c=probabilities, norm=Normalize(0, 1),
                        cmap="viridis", s=7, depthshade=False)
    ax.scatter(*X.T, facecolors="none", edgecolors="#161b25", s=24,
               linewidths=0.65, label="Measured flower", depthshade=False)
    ax.figure.colorbar(points, ax=ax, pad=0.14, shrink=0.75,
                        label="P(virginica)")
    ax.set_title("3D model probabilities · 1,815 probes")
    ax.legend(loc="upper left")


def draw_frame(ax, state, grid, shape, X, y):
    """Replay one saved linear classifier on a standardized probe grid."""
    weights, biases = state
    xx, yy, standardized = grid
    region = (standardized @ weights + biases).argmax(axis=1).reshape(shape)
    plot_regions(ax, xx, yy, region, X, y)
