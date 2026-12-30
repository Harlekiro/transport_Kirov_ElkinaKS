"""Основной расчёт. Из корня репозитория запустите python run.py."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geography import make_grid, prepare
from model import aggregate, balance, indicators, validate
from network import Routing, build_network, centers

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g")


def check(out, matrix, evening, sections, origins):
    """Эталон читается только после завершения вычислений."""
    ref = ROOT / "reference"
    for filename, actual in [("od_matrix", matrix), ("evening", evening),
                             ("origins_18715", origins)]:
        expected = pd.read_csv(ref / (filename + ".csv"), index_col=0)
        np.testing.assert_allclose(actual, expected.to_numpy(), rtol=0, atol=1e-5)
    saved = pd.read_csv(ref / "sections.csv")
    pd.testing.assert_frame_equal(sections[["period", "link_id"]], saved[["period", "link_id"]])
    np.testing.assert_allclose(sections[["q", "x_vc"]], saved[["q", "x_vc"]], rtol=0, atol=1e-5)
    message = "Проверка пройдена. Совпали 50 ячеек матриц, 14 направлений и состав потока на Ленина."
    (out / "verified.txt").write_text(message + "\n", encoding="utf8")
    print(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--car", type=float, help="Доля пользователей автомобиля, например 0.30")
    parser.add_argument("--beta", type=float, help="Коэффициент расстояния, 1/км")
    parser.add_argument("--no-check", action="store_true", help="Не сравнивать с защитой")
    args = parser.parse_args()
    p = pd.read_csv(DATA / "parameters.csv").set_index("name").value.to_dict()
    changes = {k: v for k, v in vars(args).items() if k in p and v is not None}
    p.update(changes)
    validate(p)
    out = ROOT / "results" / ("scenario" if changes or args.no_check else "base")
    out.mkdir(parents=True, exist_ok=True)
    (out / "verified.txt").unlink(missing_ok=True)
    (out / "inputs.json").write_text(json.dumps(p, indent=2), encoding="utf8")

    print("1/5. Классификация зданий, распределение жителей и мест работы", flush=True)
    buildings, population, bounds, districts, local = prepare(DATA)
    names = population.district.to_numpy()
    mo = bounds.geometry.iloc[0]
    b = buildings.reset_index()
    csv(b[["src", "osm_id", "osm_way_id", "building", "kind", "floors", "foot", "sqm",
           "home", "people", "jobs", "dist", "loc", "grid", "unit", "x", "y"]], out / "buildings.csv")

    print("2/5. Построение графа и расчёт расстояний по быстрейшим путям", flush=True)
    edges, xy, keep = build_network(DATA, mo)
    home = centers(buildings, "people", xy, keep)
    work = centers(buildings, "jobs", xy, keep)
    csv(home, out / "home.csv")
    csv(work, out / "work.csv")
    route = Routing(edges, home, work, len(xy))
    km = route.distances()
    print(f"Зоны проживания: {len(home)}, зоны работы: {len(work)}, расстояний: {km.size}")

    print("3/5. Распределение спроса и балансировка матрицы", flush=True)
    people = home.people.to_numpy()
    jobs = work.jobs.to_numpy()
    origins = people * (p["employed"] / people.sum()) * p["onsite"]
    targets = origins.sum() * jobs / jobs.sum()
    daily, log = balance(origins, targets, km, p["beta"])
    csv(pd.DataFrame(log, columns=["step", "row_error", "col_error", "max_error"]), out / "ipf.csv")
    morning = daily * p["car"] / p["occupancy"] * p["morning"]
    h, w = home.dist.to_numpy(), work.dist.to_numpy()
    matrix = aggregate(morning, h, w)
    expected_total = p["employed"] * p["onsite"] * p["car"] / p["occupancy"] * p["morning"]
    np.testing.assert_allclose(matrix.sum(), expected_total, rtol=1e-10)
    for name, array in [("od_matrix", matrix), ("evening", matrix.T)]:
        frame = pd.DataFrame(array, index=names, columns=names).rename_axis("Из района")
        csv(frame.reset_index(), out / (name + ".csv"))
    totals = population[["district", "people"]].copy()
    totals["am_out"], totals["am_in"] = matrix.sum(1), matrix.sum(0)
    totals["net_am"] = totals.am_in - totals.am_out
    csv(totals, out / "districts.csv")
    sensitivity = []
    for beta in (0.1, 0.2, 0.3):
        alt, _ = balance(origins, targets, km, beta)
        z = aggregate(alt * p["car"] / p["occupancy"] * p["morning"], h, w)
        sensitivity.append(dict(beta=beta, mean_km=np.average(km, weights=alt),
                                largest_pair=np.triu(z+z.T, 1).max(), **indicators(z)))
    csv(pd.DataFrame(sensitivity), out / "sensitivity.csv")

    print("4/5. Распределение поездок по дорогам утром и вечером", flush=True)
    hours = p["am_end"] - p["am_start"]
    for period, evening in [("am", False), ("pm", True)]:
        # Каждый маршрут хранится под исходным индексом дом–работа.
        # При возврате меняются узлы старта и финиша внутри route.assign.
        flow, mask = route.assign(morning, evening=evening)
        if not evening:
            on_lenina = mask
        duration = p[period + "_end"] - p[period + "_start"]
        edges[period + "_total"] = flow[edges.index]
        edges[period] = edges[period + "_total"] / duration
        edges["x_" + period] = edges[period] / edges.cap

    i, j = np.indices(km.shape)
    pairs = pd.DataFrame(dict(home=home.unit.to_numpy()[i.ravel()],
                              work=work.unit.to_numpy()[j.ravel()], km=km.ravel(),
                              person_day=daily.ravel(), driver_am=morning.ravel(),
                              via_18715=on_lenina))
    csv(pairs, out / "pairs.csv")
    detail = pairs.loc[on_lenina, ["home", "work", "driver_am"]].rename(columns={"driver_am":"trips"})
    detail["origin"] = names[h[i.ravel()[on_lenina]]]
    detail["per_hour"] = detail.trips / hours
    csv(detail, out / "pairs_18715.csv")
    by_area = detail.groupby("origin")[["trips", "per_hour"]].sum().reindex(names, fill_value=0)
    csv(by_area.reset_index(), out / "origins_18715.csv")
    np.testing.assert_allclose(by_area.per_hour.sum(), edges.loc[18715, "am"], atol=1e-7)
    sections = pd.read_csv(DATA / "sections.csv")
    selected = edges.loc[sections.link_id].reset_index()
    if not (selected.osm_id.astype(str) == sections.osm_id.astype(str)).all():
        raise ValueError("Изменились номера OSM у контрольных сечений")
    for field in ("lanes", "cap", "source"):
        sections[field] = selected[field]
    sections["q"] = np.where(sections.period == "Утро", selected.am, selected.pm)
    sections["x_vc"] = sections.q / sections.cap
    csv(sections, out / "sections.csv")
    csv(edges.drop(columns="geometry").reset_index(), out / "roads.csv")

    print("5/5. Выгрузка сетки и результатов для QGIS", flush=True)
    grid = make_grid(mo, buildings, home, work, morning)
    np.testing.assert_allclose(grid[["am_in", "am_out"]].sum(), expected_total, atol=1e-6)
    csv(grid.drop(columns="geometry"), out / "grid.csv")
    gpkg = out / "model.gpkg"
    gpkg.unlink(missing_ok=True)
    for layer, frame in [("grid_500m", grid), ("boundary", bounds.reset_index()),
                         ("districts", districts.reset_index()), ("localities", local.reset_index()),
                         ("roads", edges[edges.inside].reset_index())]:
        frame.to_file(gpkg, layer=layer, engine="pyogrio", index=False)

    summary = dict(**indicators(matrix), evening=matrix.T.sum(), iterations=len(log),
                   population=int(population.people.sum()), employed=p["employed"],
                   commuters=origins.sum(), car_users=origins.sum()*p["car"],
                   drivers_day=origins.sum()*p["car"]/p["occupancy"],
                   lenina_am=edges.loc[18715, "am"], lenina_pm=edges.loc[18716, "pm"],
                   cells=len(grid), active_cells=int(((grid.home>0) | (grid.jobs>0)).sum()),
                   home_zones=len(home), work_zones=len(work), edges=len(edges))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"Поездок по округу за утро: {matrix.sum():.2f}. Межрайонных в городе: {summary['share']:.2%}.")
    print(f"Улица Ленина, на север: {summary['lenina_am']:.2f} авт./ч. Файлы: {out}")
    if not changes and not args.no_check:
        check(out, matrix, matrix.T, sections, by_area.to_numpy())
    else:
        print("Сценарий. Сравнение с базовым вариантом отключено.")


if __name__ == "__main__":
    main()
