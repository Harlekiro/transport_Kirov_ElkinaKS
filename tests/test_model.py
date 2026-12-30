"""Проверки методики на малых примерах, без чтения результатов из папки reference."""
import unittest
import numpy as np
from model import aggregate, balance, indicators, validate


class ModelTests(unittest.TestCase):
    def test_ipf(self):
        rows = np.array([100., 80.])
        cols = np.array([90., 90.])
        m, log = balance(rows, cols, np.array([[1., 6.], [6., 1.]]), .2)
        np.testing.assert_allclose(m.sum(1), rows, atol=1e-7, rtol=0)
        np.testing.assert_allclose(m.sum(0), cols, atol=1e-7, rtol=0)
        self.assertGreater(m[0, 0], m[0, 1])
        self.assertLess(log[-1][-1], 1e-7)

    def test_no_distance_effect(self):
        m, _ = balance(np.array([1., 3.]), np.array([2., 2.]), np.ones((2, 2)), 0)
        np.testing.assert_allclose(m, [[.5, .5], [1.5, 1.5]])

    def test_inconsistent_totals(self):
        with self.assertRaises(ValueError):
            balance(np.array([10.]), np.array([11.]), np.ones((1, 1)), .2)

    def test_scenario(self):
        with self.assertRaises(ValueError):
            validate({"onsite": .8, "car": 23, "morning": .65})

    def test_city_denominator(self):
        z = np.array([0, 1, 4])
        m = aggregate(np.array([[7., 2., 1.], [3., 8., 4.], [2., 1., 5.]]), z, z)
        v = indicators(m)
        self.assertEqual(v["city"], 20)
        self.assertEqual(v["len_oct"], 5)
        self.assertEqual(v["share"], .25)
        self.assertEqual(v["morning"], 33)
