"""Перевод исходных объектов OSM в здания, расчётные зоны и сетку для QGIS."""
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely as sh

CRS = 32639
CELL = 500
KINDS = {
    "Дом": "apartments house residential detached semidetached_house dormitory terrace",
    "Офис": "commercial office government public civic",
    "Услуги": "retail supermarket hotel hospital school college university kindergarten healthcare",
    "Завод": "industrial warehouse factory manufacture",
    "Стройка": "construction",
}
JOB_WEIGHTS = {"Офис": 1, "БЦ": 1, "Услуги": 0.5, "Завод": 0.25}


def read_layer(data, name):
    return (gpd.read_file(data / "osm.gpkg", layer=name, engine="pyogrio")
            .set_index("src").sort_index().to_crs(CRS))


def prepare(data):
    g = read_layer(data, "areas")
    pop = pd.read_csv(data / "population.csv").set_index("dist").sort_index()
    local = pd.read_csv(data / "localities.csv").set_index("src")
    boundary = g.loc[[1, 324], ["name", "osm_id", "geometry"]].copy()
    mo, city = boundary.geometry
    districts = g.loc[pop.src.iloc[:4], ["name", "osm_id", "geometry"]].copy()
    districts.geometry = districts.geometry.intersection(city)
    districts["people"] = pop.people.iloc[:4].to_numpy()
    if sh.union_all(districts.geometry).symmetric_difference(city).area > 1:
        raise ValueError("Границы районов не покрывают город")
    loc = g.loc[local.index, ["osm_id", "geometry"]].join(local)
    rural = local.rural_weight[local.rural_weight > 0].to_dict()
    for k in rural:
        loc.at[k, "geometry"] = loc.loc[k].geometry.difference(city)

    # Внутренняя точка однозначно относит всё здание к одной территории.
    b = g[g.building.notna()].copy()
    b["foot"] = b.area
    b.geometry = b.geometry.representative_point()
    b = b[b.within(mo)].copy()
    b["dist"] = 4
    for i, geom in enumerate(districts.geometry):
        b.loc[b.within(geom), "dist"] = i
    b["kind"] = "Без оценки"
    for kind, types in KINDS.items():
        b.loc[b.building.isin(types.split()), "kind"] = kind
    housing = sh.union_all(g[g.landuse == "residential"].geometry)
    sh.prepare(housing)
    guessed = ((b.building == "yes") & b.addr_housenumber.notna()
               & b.foot.between(28, 2200) & b.amenity.isna() & b.shop.isna()
               & b.office.isna() & sh.contains(housing, b.geometry.array))
    b.loc[guessed, "kind"] = "Вероятное жильё"
    levels = pd.to_numeric(b.building_levels.str.extract(r"^([0-9]+)$", expand=False),
                           errors="coerce")
    levels = levels.where(levels.between(1, 45))
    b["floors"] = levels.fillna(levels.groupby(b.building).transform("median")).fillna(1)
    b.loc[guessed & levels.isna(), "floors"] = 1
    b["sqm"] = (b.foot * b.floors).round()
    for office in pd.read_csv(data / "offices.csv").itertuples():
        mask = b.osm_way_id.eq(str(office.way))
        if mask.sum() != 1:
            raise ValueError(f"Проверить OSM way для БЦ {office.name}")
        b.loc[mask, "kind"] = "БЦ"
        b.loc[mask, "sqm"] = office.area
        b.loc[mask, "name"] = office.name
    b["home"] = b.sqm.where(b.kind.isin(["Дом", "Вероятное жильё"]), 0)
    b["jobs"] = b.sqm * b.kind.map(JOB_WEIGHTS).fillna(0)

    # Сначала доли внутри районов. Вне города 11 населённых пунктов и остаток.
    b["people"] = b.home / b.groupby("dist").home.transform("sum") * b.dist.map(pop.people)
    b["rural"] = 0
    b["loc"] = 0
    for k, geom in loc.geometry.items():
        mask = b.within(geom)
        b.loc[mask, "loc"] = k
        if k in rural:
            b.loc[mask & (b.dist == 4), "rural"] = k
    rural[0] = 25500 - sum(rural.values())
    for k, weight in rural.items():
        mask = (b.dist == 4) & (b.rural == k)
        area = b.loc[mask, "home"]
        b.loc[mask, "people"] = area / area.sum() * weight * pop.loc[4, "people"] / 25500
    np.testing.assert_allclose(b.groupby("dist").people.sum(), pop.people, atol=1e-6)
    b["x"], b["y"] = b.geometry.x, b.geometry.y
    b["grid"] = ((b.x // CELL) * 100000 + (b.y // CELL)).astype("int64")
    # Номер unit зависит также от районов, локальных контуров и незанятых зданий.
    b["unit"] = b.groupby(["grid", "dist", "loc"], sort=True).ngroup()
    return b, pop, boundary, districts, loc


def make_grid(mo, b, home, work, morning):
    """Полные квадраты на весь округ, в том числе пустые и пограничные."""
    x0, y0, x1, y1 = mo.bounds
    x, y = np.meshgrid(np.arange(int(x0 // CELL), int(x1 // CELL) + 1),
                       np.arange(int(y0 // CELL), int(y1 // CELL) + 1))
    x, y = x.ravel(), y.ravel()
    grid = gpd.GeoDataFrame({"grid": x * 100000 + y},
                            geometry=sh.box(x*CELL, y*CELL, (x+1)*CELL, (y+1)*CELL), crs=CRS)
    grid = grid[grid.intersects(mo)].copy().set_index("grid").sort_index()
    grid["area_in_mo"] = grid.geometry.intersection(mo).area
    grid = grid.join(b.groupby("grid")[["people", "home", "jobs"]].sum())
    grid["am_out"] = home.assign(n=morning.sum(1)).groupby("grid").n.sum()
    grid["am_in"] = work.assign(n=morning.sum(0)).groupby("grid").n.sum()
    grid = grid.fillna(0)
    grid["pm_out"], grid["pm_in"] = grid.am_in, grid.am_out
    return grid.reset_index()
