#!/usr/bin/env python3
"""Train the existing 784 -> 128 -> 64 -> 10 NumPy network on MNIST CSV."""

import argparse
import json
from pathlib import Path

import numpy as np


def load_csv(path: Path):
    # The first column is the label; the remaining 784 columns are pixels.
    # MNIST CSVs normally have a header, as does the user's train.sh workflow.
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] != 785:
        raise ValueError(
            f"{path}: expected 785 columns (label + 784 pixels), "
            f"got {data.shape[1]}"
        )

    labels = data[:, 0].astype(np.int64)
    pixels = data[:, 1:]

    if np.any((labels < 0) | (labels > 9)):
        raise ValueError(f"{path}: labels must be between 0 and 9")
    if not np.all(np.isfinite(pixels)):
        raise ValueError(f"{path}: pixel data contains NaN or infinity")
    if pixels.min() < 0 or pixels.max() > 255:
        raise ValueError(f"{path}: expected pixel values in the range 0..255")

    pixels /= 255.0
    return pixels, labels


def load_params(path: Path):
    with path.open("r", encoding="utf-8") as f:
        params = json.load(f)

    expected_layers = [128, 64, 10]
    if params.get("layers") != expected_layers:
        raise ValueError(
            f"Expected architecture {expected_layers}, got {params.get('layers')}"
        )

    weights = [
        np.asarray(params["weights"][f"layer_{i}"], dtype=np.float64)
        for i in range(3)
    ]
    biases = [
        np.asarray(params["biases"][f"layer_{i}"], dtype=np.float64).reshape(-1)
        for i in range(3)
    ]

    expected_shapes = [(128, 784), (64, 128), (10, 64)]
    for i, (w, shape) in enumerate(zip(weights, expected_shapes)):
        if w.shape != shape:
            raise ValueError(f"layer_{i} weights: expected {shape}, got {w.shape}")
        if biases[i].shape != (shape[0],):
            raise ValueError(
                f"layer_{i} biases: expected {(shape[0],)}, got {biases[i].shape}"
            )
    return params, weights, biases


def save_params(path: Path, params, weights, biases):
    for i in range(3):
        params["weights"][f"layer_{i}"] = weights[i].tolist()
        params["biases"][f"layer_{i}"] = biases[i].tolist()

    # Write atomically so an interrupted run does not leave broken JSON.
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(params, f)
    temp_path.replace(path)


def forward(x, weights, biases):
    z1 = x @ weights[0].T + biases[0]
    a1 = np.maximum(z1, 0.0)

    z2 = a1 @ weights[1].T + biases[1]
    a2 = np.maximum(z2, 0.0)

    # Output layer is linear: these are logits, not ReLU activations.
    logits = a2 @ weights[2].T + biases[2]
    return z1, a1, z2, a2, logits


def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def train_batch(x, y, weights, biases, learning_rate):
    z1, a1, z2, a2, logits = forward(x, weights, biases)
    probabilities = softmax(logits)
    batch_size = x.shape[0]

    loss = -np.log(
        np.clip(probabilities[np.arange(batch_size), y], 1e-12, 1.0)
    ).mean()
    accuracy = (np.argmax(probabilities, axis=1) == y).mean()

    # Softmax + cross-entropy: derivative with respect to output logits.
    delta3 = probabilities
    delta3[np.arange(batch_size), y] -= 1.0
    delta3 /= batch_size

    grad_w3 = delta3.T @ a2
    grad_b3 = delta3.sum(axis=0)

    delta2 = (delta3 @ weights[2]) * (z2 > 0)
    grad_w2 = delta2.T @ a1
    grad_b2 = delta2.sum(axis=0)

    delta1 = (delta2 @ weights[1]) * (z1 > 0)
    grad_w1 = delta1.T @ x
    grad_b1 = delta1.sum(axis=0)

    weights[2] -= learning_rate * grad_w3
    biases[2] -= learning_rate * grad_b3
    weights[1] -= learning_rate * grad_w2
    biases[1] -= learning_rate * grad_b2
    weights[0] -= learning_rate * grad_w1
    biases[0] -= learning_rate * grad_b1

    return float(loss), float(accuracy)


def evaluate(x, y, weights, biases, batch_size):
    correct = 0
    total_loss = 0.0
    for start in range(0, len(y), batch_size):
        xb = x[start:start + batch_size].astype(np.float64, copy=False)
        yb = y[start:start + batch_size]
        _, _, _, _, logits = forward(xb, weights, biases)
        probs = softmax(logits)
        total_loss += -np.log(
            np.clip(probs[np.arange(len(yb)), yb], 1e-12, 1.0)
        ).sum()
        correct += int((np.argmax(probs, axis=1) == yb).sum())
    return total_loss / len(y), correct / len(y)


def main():
    parser = argparse.ArgumentParser(
        description="Train the existing MNIST NumPy network."
    )
    parser.add_argument("dataset", help="MNIST CSV: label + 784 pixel columns")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--test", help="Optional separate MNIST test CSV")
    parser.add_argument(
        "--params",
        default=str(Path(__file__).resolve().with_name("params.json")),
        help="Parameter JSON file (default: params.json next to train.py)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("--epochs and --batch-size must be positive; --lr must be > 0")

    dataset_path = Path(args.dataset)
    params_path = Path(args.params)
    x_train, y_train = load_csv(dataset_path)
    params, weights, biases = load_params(params_path)

    test_data = load_csv(Path(args.test)) if args.test else None
    rng = np.random.default_rng(args.seed)

    print(f"Trainingsbilder: {len(y_train)}")
    print(f"Architektur: 784 -> 128 -> 64 -> 10")
    print(f"Epochs: {args.epochs} | Batchgröße: {args.batch_size} | LR: {args.lr}")
    print("Training startet ...")

    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(y_train))
        x_shuffled = x_train[order]
        y_shuffled = y_train[order]

        loss_sum = 0.0
        correct_sum = 0
        seen = 0

        for start in range(0, len(y_train), args.batch_size):
            xb = x_shuffled[start:start + args.batch_size].astype(
                np.float64, copy=False
            )
            yb = y_shuffled[start:start + args.batch_size]
            loss, accuracy = train_batch(xb, yb, weights, biases, args.lr)
            batch_len = len(yb)
            loss_sum += loss * batch_len
            correct_sum += int(round(accuracy * batch_len))
            seen += batch_len

        train_loss = loss_sum / seen
        train_accuracy = correct_sum / seen

        if test_data:
            test_loss, test_accuracy = evaluate(
                test_data[0], test_data[1], weights, biases, args.batch_size
            )
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"Loss: {train_loss:.4f} | Train-Acc: {train_accuracy:.2%} | "
                f"Test-Loss: {test_loss:.4f} | Test-Acc: {test_accuracy:.2%}"
            )
        else:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"Loss: {train_loss:.4f} | Train-Acc: {train_accuracy:.2%}"
            )

        save_params(params_path, params, weights, biases)

    print(f"Training abgeschlossen. Parameter gespeichert: {params_path}")


if __name__ == "__main__":
    main()
