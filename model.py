"""Аналитическое ядро модели. Все поездки — математические ожидания без округления."""
import numpy as np


def balance(origins, destinations, km, beta, tolerance=1e-7, limit=500):
    """Двухсторонняя гравитационная модель, метод пропорциональной подгонки IPF."""
    if not np.isclose(origins.sum(), destinations.sum(), atol=1e-6, rtol=0):
        raise ValueError("Разные суммы отправлений и прибытий")
    if (origins <= 0).any() or (destinations <= 0).any() or not np.isfinite(km).all():
        raise ValueError("Требуются положительные итоги и конечные расстояния")
    matrix = np.outer(origins, destinations) * np.exp(-beta * km)
    log = []
    for step in range(1, limit + 1):
        matrix *= (origins / matrix.sum(axis=1))[:, None]
        matrix *= destinations / matrix.sum(axis=0)
        rows = np.max(abs(matrix.sum(axis=1) - origins))
        cols = np.max(abs(matrix.sum(axis=0) - destinations))
        log.append((step, rows, cols, max(rows, cols)))
        if max(rows, cols) < tolerance:
            return matrix, log
    raise RuntimeError(f"За {limit} шагов не достигнута точность {tolerance}")


def aggregate(trips, home_dist, work_dist):
    """Итоги по четырём городским районам и сельской части округа."""
    return np.array([[trips[home_dist == i][:, work_dist == j].sum()
                      for j in range(5)] for i in range(5)])


def indicators(matrix):
    city = matrix[:4, :4]
    inter = city.sum() - city.trace()
    return dict(morning=matrix.sum(), city=city.sum(), interdistrict=inter,
                share=inter / city.sum(), len_oct=matrix[0, 1] + matrix[1, 0])


def validate(p):
    for k in ("onsite", "car", "morning"):
        if not 0 < p[k] <= 1:
            raise ValueError(f"{k} должен быть задан долей от 0 до 1, исключая ноль")
    if not (p["employed"] > 0 and p["occupancy"] >= 1 and p["beta"] >= 0):
        raise ValueError("Проверьте занятость, заполняемость и коэффициент расстояния")
    if not (0 <= p["am_start"] < p["am_end"] <= p["pm_start"] < p["pm_end"] <= 24):
        raise ValueError("Проверьте границы интервалов в parameters.csv")
