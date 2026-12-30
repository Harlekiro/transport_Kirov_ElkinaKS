"""Ориентированный граф OSM. Длины в метрах, время в секундах, скорость в км/ч."""
from collections import Counter

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from geography import CRS, read_layer

SPEED = dict(trunk=55, primary=45, secondary=35, tertiary=30,
             unclassified=25, residential=20, living=10)
K = [0, 1, .95, .90, .86, .84]


def number(value):
    return int(value) if str(value).isdigit() and 0 < int(value) <= 7 else None


def build_network(data, mo):
    ways = read_layer(data, "ways")
    ways = ways[ways.intersects(mo.buffer(1200))].copy()
    access = ways[["motorcar", "motor_vehicle", "vehicle", "access"]].bfill(axis=1).iloc[:, 0]
    ways = ways[~access.isin(["no", "private", "agricultural", "forestry", "delivery", "customers"])]
    frequency = Counter(p for g in ways.geometry for p in g.coords)
    vertices, links = {}, []
    segment = 0
    for row in ways.itertuples():
        speed = SPEED[row.highway.split("_")[0]]
        if row.highway.endswith("link"):
            speed = min(speed, 25)
        if str(row.maxspeed).isdigit() and int(row.maxspeed) > 0:
            speed = min(speed, int(row.maxspeed))
        if row.surface in ("ground", "dirt", "unpaved", "sand", "earth", "gravel"):
            speed = min(speed, 15)
        oneway = row.oneway
        if pd.isna(oneway):
            oneway = "yes" if row.junction == "roundabout" else "no"
        dirs = [1] if oneway in ("yes", "true", "1") else [-1] if oneway == "-1" else [1, -1]
        coords = list(row.geometry.coords)
        start = 0
        for end in range(1, len(coords)):
            # Режем в общих вершинах, в конце линии и по достижении 125 м по прямой.
            if (frequency[coords[end]] < 2 and end < len(coords) - 1
                    and np.linalg.norm(np.subtract(coords[end], coords[start])) < 125):
                continue
            piece = coords[start:end+1]
            start = end
            if piece[-1] == piece[0]:
                continue
            segment += 1
            for direction in dirs:
                path = piece[::direction]
                geom = LineString(path)
                if geom.length < .05:
                    continue
                u, v = [vertices.setdefault(p, len(vertices)) for p in (path[0], path[-1])]
                total = number(row.lanes)
                lanes = number(row.lanes_forward if direction == 1 else row.lanes_backward)
                if lanes:
                    source = "По направлению"
                elif total and len(dirs) == 1:
                    lanes, source = total, "Односторонняя"
                elif total:
                    lanes = max(1, total // 2)
                    source = "Поровну" if total % 2 == 0 else "Нечётное число"
                else:
                    lanes, source = 1, "Допущение"
                lanes = min(5, lanes)
                name = row.name if isinstance(row.name, str) else row.ref
                links.append([segment, row.osm_id, name, row.highway, u, v, direction,
                              total, lanes, source, speed, geom.length, geom.length*3.6/speed, geom])
    columns = "seg osm_id street hw u v direction lanes_all lanes source speed metres seconds geometry"
    edges = gpd.GeoDataFrame(links, columns=columns.split(), crs=CRS)
    # Номера дуг фиксированы для совместимости со слайдами. Сортировка
    # одинаковых по длине дуг может зависеть от ОС и процессора.
    ids = pd.read_csv(data / "link_ids.csv")
    edges = edges.merge(ids, how="inner", on=["seg", "direction"], validate="one_to_one")
    edges = edges.set_index("link_id").sort_index()
    if len(edges) != len(ids) or edges.duplicated(["u", "v"]).any():
        raise ValueError("Геометрия не соответствует справочнику дуг базового снимка")
    # Публикация Кировской области об участке Михеева, см. docs/sources.txt.
    mask = (edges.osm_id == "1421698568") & (edges.metres > 300)
    edges.loc[mask, ["lanes_all", "lanes", "source"]] = [4, 2, "Публикация 2025"]
    edges["cap"] = 800 * edges.lanes * np.take(K, edges.lanes)
    edges["inside"] = edges.geometry.interpolate(.5, normalized=True).within(mo)
    n = len(vertices)
    graph = csr_matrix((edges.seconds, (edges.u, edges.v)), shape=(n, n))
    _, component = connected_components(graph, connection="strong")
    keep = component == np.bincount(component).argmax()
    return edges[keep[edges.u] & keep[edges.v]].copy(), np.array(list(vertices)), keep


def centers(buildings, weight, xy, keep):
    b = buildings[buildings[weight] > 0].copy()
    for c in ("x", "y"):
        b[c] *= b[weight]
    groups = b.groupby("unit").agg({"x":"sum", "y":"sum", "dist":"first",
                                   "grid":"first", "loc":"first", weight:"sum"})
    for c in ("x", "y"):
        groups[c] /= groups[weight]
    offset, ix = cKDTree(xy[keep]).query(groups[["x", "y"]])
    groups["offset_m"] = offset
    groups["node"] = np.flatnonzero(keep)[ix]
    return groups.reset_index()


class Routing:
    """Для каждого места назначения строим дерево на обратном графе."""
    def __init__(self, edges, home, work, n):
        self.home, self.work = home, work
        self.graph = csr_matrix((edges.seconds, (edges.u, edges.v)), shape=(n, n))
        self.index = csr_matrix((edges.index + 1, (edges.u, edges.v)), shape=(n, n))
        self.length = np.zeros(edges.index.max() + 1)
        self.length[edges.index] = edges.metres

    def steps(self, evening=False):
        i, j = np.indices((len(self.home), len(self.work)))
        src, dst = self.home.node.to_numpy()[i.ravel()], self.work.node.to_numpy()[j.ravel()]
        if evening:
            src, dst = dst, src
        nodes, idx = np.unique(dst, return_inverse=True)
        _, pred = dijkstra(self.graph.T.tocsr(), indices=nodes, return_predecessors=True)
        active = np.flatnonzero(src != dst)
        while active.size:
            u = src[active]
            v = pred[idx[active], u]
            if (v < 0).any():
                raise ValueError("Недостижимая зона назначения")
            links = np.asarray(self.index[u, v]).ravel() - 1
            if (links < 0).any():
                raise ValueError("Не найдена дуга графа")
            yield active, links
            src[active] = v
            active = active[v != dst[active]]

    def distances(self):
        metres = np.zeros(len(self.home) * len(self.work))
        for pairs, links in self.steps():
            metres[pairs] += self.length[links]
        full = (metres.reshape(len(self.home), len(self.work))
                + self.home.offset_m.to_numpy()[:, None] + self.work.offset_m.to_numpy()[None, :])
        return (full / 1000).clip(.5)

    def assign(self, trips, evening=False):
        flow = np.zeros_like(self.length)
        selected = np.zeros(trips.size, dtype=bool)
        for pairs, links in self.steps(evening):
            flow += np.bincount(links, weights=trips.ravel()[pairs], minlength=len(flow))
            selected[pairs[links == 18715]] = True
        return flow, selected
