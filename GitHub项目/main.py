"""Fit the course models, evaluate held-out samples, and save the figures."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import (draw_frame, plot_boundary_3d, plot_probabilities,
                   plot_probability_3d, plot_regions)

DATA = Path(__file__).resolve().parent / "data"


def save(fig, out, name):
    try:
        fig.savefig(out / f"{name}.png", dpi=160)
        print(f"SAVED {name}")
    finally:
        plt.close(fig)


def plot_replay(out, xx, yy, standardized_grid, X, y):
    history = np.genfromtxt(DATA / "learning_history.csv", delimiter=",", names=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    with np.load(DATA / "learning_states.npz", allow_pickle=False) as states:
        weights, biases = states["weights"], states["biases"]
    for ax, epoch in zip(axes.flat, (0, 15, 300)):
        draw_frame(ax, (weights[epoch], biases[epoch]),
                   (xx, yy, standardized_grid), xx.shape, X, y)
        ax.set_title(f"Epoch {epoch} · validation {history['val_accuracy'][epoch]:.1%}")
    ax = axes[1, 1]
    for field, label in (("train_accuracy", "Train"), ("val_accuracy", "Validation")):
        ax.plot(history["epoch"], history[field] * 100, label=label)
    for epoch in (0, 15, 300):
        ax.axvline(epoch, color="0.65", linestyle=":", linewidth=0.8)
    ax.set(xlabel="Epoch", ylabel="Accuracy (%)", ylim=(0, 102),
           title="Accuracy across saved states")
    ax.legend()
    save(fig, out, "learning_replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--completed", action="store_true",
                        help="Retained for compatibility. Any unfinished plot fails the run.")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=0.3,
                                  stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    grid = scaler.transform(np.column_stack((xx.ravel(), yy.ravel())))
    models = (
        ("logistic", "Logistic regression", LogisticRegression(max_iter=500)),
        ("forest", "Random forest", RandomForestClassifier(n_estimators=100, random_state=42)),
    )
    for name, title, model in models:
        model.fit(scaler.transform(X[train]), y[train])
        predicted = model.predict(scaler.transform(X[val]))
        correct = np.count_nonzero(predicted == y[val])
        print(f"{title}: {correct}/{len(val)} ({correct / len(val):.1%})")
        print(confusion_matrix(y[val], predicted, labels=[0, 1, 2]))
        for index, label in zip(val[predicted != y[val]], predicted[predicted != y[val]]):
            print(f"  row {index}, {X[index]} cm, {iris.target_names[y[index]]} -> {iris.target_names[label]}")

        prob = model.predict_proba(grid)
        regions = model.classes_[prob.argmax(axis=1)].reshape(xx.shape)
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        plot_regions(ax, xx, yy, regions, X, y)
        ax.set_title(title + " · decision regions")
        save(fig, args.out, f"{name}_regions")

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
        plot_probabilities(axes, xx, yy, prob.reshape(*xx.shape, -1),
                           iris.target_names[model.classes_])
        fig.suptitle(title + " · class probabilities")
        save(fig, args.out, f"{name}_probabilities")

    mask = y > 0
    X3, y3 = iris.data[mask][:, [1, 2, 3]], y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    print("Binary model weights and intercept:", model3.coef_[0], model3.intercept_[0])
    for name, draw in (("boundary_3d", plot_boundary_3d),
                       ("probability_3d", plot_probability_3d)):
        fig = plt.figure(figsize=(8, 5.6), layout="constrained")
        ax = fig.add_subplot(projection="3d")
        draw(ax, model3, X3, y3)
        save(fig, args.out, name)

    plot_replay(args.out, xx, yy, grid, X, y)
    print("Unfinished plotting calls: 0")


if __name__ == "__main__":
    main()
