"""Воспроизведение спроса без установки сторонних пакетов. Python 3.10+."""
import csv
import gzip
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PREP = DATA / "prepared"


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main():
    p = {r["name"]: float(r["value"]) for r in read(DATA / "parameters.csv")}
    homes, jobs = read(PREP / "home.csv"), read(PREP / "work.csv")
    residents = sum(float(h["people"]) for h in homes)
    weight = sum(float(w["jobs"]) for w in jobs)
    total = p["employed"] * p["onsite"]
    origins = [total * float(h["people"]) / residents for h in homes]
    targets = [total * float(w["jobs"]) / weight for w in jobs]

    # Прочитать длины ранее построенных маршрутов, без чисел поездок.
    matrix, selected = [], []
    with gzip.open(PREP / "paths.csv.gz", "rt", encoding="ascii") as stream:
        rows = csv.DictReader(stream)
        for i, home in enumerate(homes):
            line = []
            for j, job in enumerate(jobs):
                route = next(rows)
                if (route["home"], route["work"]) != (home["unit"], job["unit"]):
                    raise ValueError("Нарушена последовательность зон")
                if route["via_18715"] == "1":
                    selected.append((i, j))
                distance = float(route["km"])
                line.append(origins[i]*targets[j]*math.exp(-p["beta"]*distance))
            matrix.append(line)
        if next(rows, None) is not None:
            raise ValueError("Лишние маршруты в таблице")

    # Один шаг IPF включает корректировку строк, затем столбцов.
    for step in range(1, 501):
        for i, row in enumerate(matrix):
            factor = origins[i] / sum(row)
            matrix[i] = [x * factor for x in row]
        factors = [n / sum(col) for n, col in zip(targets, zip(*matrix))]
        matrix = [[x * k for x, k in zip(row, factors)] for row in matrix]
        row_error = max(abs(n - sum(row)) for n, row in zip(origins, matrix))
        col_error = max(abs(n - sum(col)) for n, col in zip(targets, zip(*matrix)))
        if max(row_error, col_error) < 1e-7:
            break
    else:
        raise ValueError("Предел итераций исчерпан")

    k = p["car"] / p["occupancy"] * p["morning"]
    districts = [[0.0] * 5 for _ in range(5)]
    for h, row in zip(homes, matrix):
        for w, people in zip(jobs, row):
            districts[int(h["dist"])][int(w["dist"])] += people*k
    names = [r["district"] for r in read(DATA / "population.csv")]
    out = ROOT / "results/quick"
    out.mkdir(parents=True, exist_ok=True)
    for name, values in [("od_matrix", districts), ("evening", zip(*districts))]:
        with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as file:
            table = csv.writer(file)
            table.writerow(["Из района"] + names)
            for label, row in zip(names, values):
                table.writerow([label, *row])
    am = sum(map(sum, districts))
    city = sum(sum(row[:4]) for row in districts[:4])
    inter = city - sum(districts[i][i] for i in range(4))
    period = sum(matrix[i][j] for i, j in selected)*k
    hourly = period / (p["am_end"] - p["am_start"])
    print(f"Итераций: {step}. По округу: {am:.2f} утром и {am:.2f} вечером.")
    print(f"В городе: {city:.2f}. Между районами: {inter:.2f} ({inter/city:.2%}).")
    print(f"Ленинский и Октябрьский: {districts[0][1]+districts[1][0]:.2f}.")
    print(f"Ленина на север: {period:.2f} за утро, {hourly:.2f} авт./ч.")
    print(f"Матрицы: {out}")


if __name__ == "__main__":
    main()
