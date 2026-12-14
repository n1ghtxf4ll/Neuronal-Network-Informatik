import tkinter as tk
import argparse
import json
from pathlib import Path
import numpy as np

SIZE = 16
grid_state = np.zeros((SIZE, SIZE), dtype=float)
mode = {"value": 1}
mouse = {"down": False}
PIXEL_SIZE = 20
CANVAS_SIZE = SIZE * PIXEL_SIZE
pixels = []

parser = argparse.ArgumentParser(description="Neuronal Network Python Script")

parser.add_argument("--gui", "-g", action="store_true", help="Aktiviert Grafik")
parser.add_argument("--train", "-t", action="store_true", help="Trainiert")
parser.add_argument("--picture", "-p", type=float, nargs="+")
parser.add_argument("--label", "-l", type=int)

args = parser.parse_args()

if args.gui == False:
    if args.picture == None:
        raise Exception("No Picture to analyze!")
    elif args.train and (args.label >=10 or args.label <=0):
        raise Exception("No valid Label was set!")

train = args.train
gui = args.gui
picture = args.picture
arglabel = args.label

def ReLU(z):
    return np.maximum(0, z)

def layer(activation, weights, biases):
    weights = np.asarray(weights, dtype=float)
    biases = np.asarray(biases, dtype=float)
    z = weights @ activation + biases
    return ReLU(z)

def get_json():
    base_dir = Path(__file__).resolve().parent

    with (base_dir / "params.json").open("r", encoding="utf-8") as file:
        params = json.load(file)

    return params

def calc_out(picture):
    params = get_json()
    layers = params["layers"]
    weights = params["weights"]
    biases = params["biases"]

    activation = picture
    for i in range(len(layers)):
        activation = layer(activation, weights[f"layer_{i}"], biases[f"layer_{i}"])
    out = activation
    return out

def paint(row, col):
    grid_state[row, col] = mode["value"]
    canvas.itemconfigure(
        pixels[row][col],
        fill="black" if mode["value"] else "white"
    )

def get_pixel(event):
    col = min(SIZE - 1, max(0, event.x // PIXEL_SIZE))
    row = min(SIZE - 1, max(0, event.y // PIXEL_SIZE))
    return row, col

def start_paint(event):
    mouse["down"] = True
    row, col = get_pixel(event)
    paint(row, col)

def drag_paint(event):
    if mouse["down"]:
        row, col = get_pixel(event)
        paint(row, col)

def stop_paint(event):
    mouse["down"] = False



def calc_cost(activation, targets):
    activation = np.asarray(activation, dtype=float).reshape(1, -1)
    targets = np.asarray(targets, dtype=float).reshape(1, -1)
    return np.mean(np.sum((activation - targets) ** 2, axis=1))

def backpropagation(activation, target_digit):
    targets = np.zeros(10, dtype=float)
    targets[target_digit] = 1.0
    cost = calc_cost(activation, targets)



def finish(label=None, result_window=None):
    global gui, train, picture, arglabel
    if gui:
        if label is None and train:
            choose_target()
            return

        picture = grid_state.reshape(-1).astype(np.uint8)#
        picture = use_picture(picture)
    else:
        label = arglabel
    out = calc_out(picture)
    if train:
        backpropagation(out, label)
    if result_window is not None:
        result_window.destroy()
    if gui:
        show_result(out)
    else:
        print(out)
    root.withdraw()

def softmax(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    values = values - np.max(values)
    exp_values = np.exp(values)
    return exp_values / np.sum(exp_values)

def show_result(out):
    probabilities = softmax(out)
    prediction = int(np.argmax(probabilities))
    result_window = tk.Toplevel(root)
    result_window.grab_set()
    result_window.title("Ergebnis")

    tk.Label(
        result_window,
        text="Wahrscheinlichkeiten",
        font=("Arial", 14, "bold")
    ).grid(row=0, column=0, columnspan=2, pady=(10, 8))

    for digit, probability in enumerate(probabilities):
        percent = round(float(probability) * 100)
        tk.Label(
            result_window,
            text=f"{digit}:",
            font=("Arial", 12)
        ).grid(row=digit + 1, column=0, sticky="e", padx=(10, 5), pady=2)
        tk.Label(
            result_window,
            text=f"{percent} %",
            font=("Arial", 12)
        ).grid(row=digit + 1, column=1, sticky="w", padx=(5, 10), pady=2)

    tk.Label(
        result_window,
        text=f"Ergebnis: {prediction}",
        font=("Arial", 16, "bold")
    ).grid(row=12, column=0, columnspan=2, pady=(12, 10))

    def close_result():
        result_window.destroy()
        root.destroy()

    result_window.protocol("WM_DELETE_WINDOW", close_result)
    tk.Button(
        result_window,
        text="Schließen",
        command=close_result
    ).grid(row=13, column=0, columnspan=2, pady=(0, 10))

def choose_target():
    target_window = tk.Toplevel(root)
    target_window.title("Ziffer auswahlen")
    target_window.transient(root)
    target_window.grab_set()

    tk.Label(
        target_window,
        text="Welche Ziffer hast du eingezeichnet?",
        font=("Arial", 12)
    ).grid(row=0, column=0, columnspan=5, pady=10)

    def select_target(target_digit):
        finish(target_digit, target_window)

    for digit in range(10):
        row = 1 + digit // 5
        column = digit % 5
        tk.Button(
            target_window,
            text=str(digit),
            width=5,
            height=2,
            command=lambda d=digit: select_target(d)
        ).grid(row=row, column=column, padx=5, pady=5)

def use_picture(picture):
    return np.asarray(picture, dtype=float)

if gui:
    root = tk.Tk()
    root.title("Zahl zeichnen")
    root.bind_all("<ButtonRelease-1>", stop_paint)

    canvas = tk.Canvas(
        root,
        width=CANVAS_SIZE,
        height=CANVAS_SIZE,
        bg="white",
        highlightthickness=1,
        highlightbackground="black"
    )
    canvas.grid(row=0, column=0, columnspan=SIZE)
    canvas.bind("<Button-1>", start_paint)
    canvas.bind("<B1-Motion>", drag_paint)

    for row in range(SIZE):
        row_pixels = []
        for col in range(SIZE):
            x1 = col * PIXEL_SIZE
            y1 = row * PIXEL_SIZE
            x2 = x1 + PIXEL_SIZE
            y2 = y1 + PIXEL_SIZE
            pixel = canvas.create_rectangle(
                x1, y1, x2, y2,
                fill="white",
                outline=""
            )
            row_pixels.append(pixel)
        pixels.append(row_pixels)

    tk.Button(root, text="Zeichnen", command=lambda: mode.update(value=1)).grid(
        row=SIZE, column=0, columnspan=8
    )
    tk.Button(root, text="Radieren", command=lambda: mode.update(value=0)).grid(
        row=SIZE, column=8, columnspan=8
    )
    tk.Button(root, text="Fertig", command=finish).grid(
        row=SIZE + 1, column=0, columnspan=SIZE
    )

    root.mainloop()
else:
    finish()
