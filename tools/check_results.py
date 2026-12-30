"""Сверка файлов после python run.py и python quick.py. Нужна только стандартная библиотека."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.reader(f))


def compare(x, expected, description, tol=1e-5):
    if not math.isclose(float(x), float(expected), abs_tol=tol, rel_tol=0):
        raise ValueError(f"{description}: {x} вместо {expected}")


for name in ["od_matrix.csv", "evening.csv"]:
    reference = read(ROOT / "reference" / name)
    for mode in ["quick", "base"]:
        matrix = read(OUT / mode / name)
        if len(matrix) != 6 or matrix[0] != reference[0]:
            raise ValueError(name)
        for i in range(1, 6):
            if matrix[i][0] != reference[i][0]:
                raise ValueError("Нарушен порядок районов")
            for j in range(1, 6):
                compare(matrix[i][j], reference[i][j], f"{mode}, {name}, {i}, {j}")
summary = json.loads((OUT / "base/summary.json").read_text())
for key, expected in {"morning":25439.44, "city":23472.119929, "share":.5251341394,
                      "lenina_am":730.12017129, "lenina_pm":487.38198970,
                      "cells":3308, "home_zones":844, "work_zones":332}.items():
    compare(summary[key], expected, key)
grid = read(OUT / "base/grid.csv")[1:]
for i, total in [(2, 500987), (5, 25439.44), (6, 25439.44), (7, 25439.44), (8, 25439.44)]:
    compare(sum(float(row[i]) for row in grid), total, f"Сетка, столбец {i}")
with (OUT / "base/pairs_18715.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
    compare(len(rows), 23218, "Число связей через 18715")
    compare(sum(float(r["trips"]) for r in rows)/2, summary["lenina_am"], "Ленина")
print("OK. Два запуска дают те же матрицы, что и на защите. Сетка и участок 18715 проверены.")
