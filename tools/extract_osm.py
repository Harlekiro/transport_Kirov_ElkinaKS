"""Необязательно. Повторная выборка объектов по спискам OSM ID из областного PBF."""
import argparse
import hashlib
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SHA256 = "8d567306139da2739e9b68a5752cba275fe17d3a2462169a5a98051112959dcc"
LAYERS = {
    "areas": ("multipolygons", ["osm_id", "osm_way_id", "name", "building", "landuse",
                                "amenity", "office", "shop"], ["building:levels", "addr:housenumber"]),
    "ways": ("lines", ["osm_id", "name", "highway"],
             ["motorcar", "motor_vehicle", "vehicle", "access", "maxspeed", "surface",
              "oneway", "junction", "lanes", "lanes:forward", "lanes:backward", "ref"]),
}


def extract(pbf, name):
    layer, columns, tags = LAYERS[name]
    ids = pd.read_csv(DATA / (name+"_ids.csv"), dtype=str).set_index("src")
    # Фильтр по рамке уменьшает объём в памяти. Точный отбор определяют ID.
    raw = gpd.read_file(pbf, layer=layer, engine="pyogrio", columns=columns+["other_tags"],
                        bbox=(48.0, 58.0, 51.0, 59.4))
    idcols = list(ids.columns)
    raw = raw.merge(ids.reset_index(), on=idcols, how="inner", validate="one_to_one")
    if len(raw) != len(ids):
        raise ValueError(f"{name}: найдено {len(raw)} из {len(ids)} объектов")
    raw["src"] = raw.src.astype("int64")
    for key in tags:
        raw[key.replace(":", "_")] = raw.other_tags.str.extract('"'+key+'"=>"([^"]+)"', expand=False)
    return raw[["src", *columns, "geometry", *[k.replace(":", "_") for k in tags]]].sort_values("src")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pbf", type=Path, help="Снимок Кировской области от 15 декабря 2026 г.")
    args = parser.parse_args()
    with args.pbf.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError("Нужна точная версия исходного PBF. См. docs/data.md")
    out = ROOT / "results/osm.gpkg"
    out.parent.mkdir(exist_ok=True)
    out.unlink(missing_ok=True)
    for name in LAYERS:
        print(f"Чтение {name}", flush=True)
        layer = extract(args.pbf, name)
        layer.to_file(out, layer=name, index=False)
        expected = gpd.read_file(DATA / "osm.gpkg", layer=name).sort_values("src")
        obtained = gpd.read_file(out, layer=name).sort_values("src")
        pd.testing.assert_frame_equal(obtained.drop(columns="geometry"), expected.drop(columns="geometry"))
        if not obtained.geometry.geom_equals_exact(expected.geometry, tolerance=1e-10).all():
            raise ValueError(f"Геометрия {name} не совпала")
        print(name, len(layer), "объектов. Совпадают все поля и геометрия", flush=True)


if __name__ == "__main__":
    main()
