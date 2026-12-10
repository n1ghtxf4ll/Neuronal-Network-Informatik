import tkinter as tk
import json
from pathlib import Path
import numpy as np

SIZE = 16
grid_state = np.zeros((SIZE, SIZE), dtype=float)
mode = {"value": 1}
mouse = {"down": False}
cells = []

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
    cells[row][col].configure(
        bg="black" if mode["value"] else "white"
    )

def start_paint(event, row, col):
    mouse["down"] = True
    paint(row, col)

def enter_cell(event, row, col):
    if mouse["down"]:
        paint(row, col)

def stop_paint(event):
    mouse["down"] = False



def calc_cost(activation, targets):
    return 0.5*np.mean(np.sum((activation - targets)**2, axis=1))

def backpropagation(activation):
    cost = calc_cost(activation, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    print(cost)



def finish():
    picture = grid_state.reshape(-1).astype(np.uint8)#
    picture = use_picture(picture)
    out = calc_out(picture)
    # End Screen
    backpropagation(out)

def use_picture(picture):
    return np.asarray(picture, dtype=float)

root = tk.Tk()
root.title("Zahl zeichnen")
root.bind_all("<ButtonRelease-1>", stop_paint)

for row in range(SIZE):
    row_cells = []
    for col in range(SIZE):
        cell = tk.Button(root, width=2, height=1, bg="white")
        cell.grid(row=row, column=col)
        cell.bind("<Button-1>", lambda e, r=row, c=col: start_paint(e, r, c))
        cell.bind("<Enter>", lambda e, r=row, c=col: enter_cell(e, r, c))
        row_cells.append(cell)
    cells.append(row_cells)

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
