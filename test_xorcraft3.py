import random
import unittest
from itertools import permutations, product
from xorcraft3 import fit


def brute(shape, data):
    u, v, w = shape
    return min(
        sum(
            cost for i, j, k, target, cost in data
            if x[i] ^ x[u+j] ^ x[u+v+k] != target
        )
        for x in product((0, 1), repeat=u+v+w)
    )


class TestFit(unittest.TestCase):
    def test_consistent(self):
        data = [(0, 0, 0, 1, 4), (0, 1, 0, 0, 3), (1, 1, 0, 1, 7)]
        model = fit((2, 2, 1), data)
        self.assertEqual(model.cost, 0)
        self.assertEqual(model.predict(1, 0, 0), 0)

    def test_conflicting(self):
        big = 1 << 200
        data = [(0, 0, 0, 0, big), (0, 0, 0, 1, big+2), (0, 0, 0, 0, 1)]
        model = fit((1, 1, 1), data)
        self.assertEqual(model.cost, big + 1)
        self.assertEqual(model.predict(0, 0, 0), 1)

    def test_empty_and_ties(self):
        m = fit((2, 3, 5), [])
        self.assertEqual(m.switches, ((0, 0), (0, 0, 0), (0, 0, 0, 0, 0)))
        self.assertEqual(m.cost, 0)
        self.assertEqual(m.patterns, 8)
        data = [(0, 0, 0, 0, 2), (0, 0, 0, 1, 2)]
        self.assertEqual(fit((2, 3, 5), data).switches, m.switches)

    def test_exact_random(self):
        rng = random.Random(314159)
        for shape in list(permutations((1, 2, 3))) + [(2, 2, 2), (3, 2, 3), (4, 1, 4), (3, 3, 3)]:
            for _ in range(30):
                data = [
                    (*(rng.randrange(d) for d in shape), rng.randrange(2), rng.randrange(15))
                    for _ in range(rng.randrange(30))
                ]
                expected = brute(shape, data)
                ans = fit(shape, iter(data))
                loss = sum(w for i, j, k, t, w in data if ans.predict(i, j, k) != t)
                self.assertEqual((ans.cost, loss), (expected, expected))
                self.assertEqual(ans, fit(shape, reversed(data)))

    def test_cost_limit(self):
        self.assertEqual(fit((1000, 1, 2), [], max_patterns=2).patterns, 2)
        with self.assertRaises(ValueError):
            fit((1000, 1, 2), [], max_patterns=1)
        with self.assertRaises(ValueError):
            fit((1000, 1, 3), [], max_patterns=3)

    def test_invalid(self):
        for shape in ((1, 2), (0, 1, 1), (1, 2.5, 3)):
            with self.assertRaises(ValueError):
                fit(shape, [])
        for sample in ((1, 0, 0, 0, 1), (-1, 0, 0, 0, 1), (0, 0, 0, 2, 1),
                       (0, 0, 0, 0, -1), (0, 0, 0, 1, True)):
            with self.assertRaises(ValueError):
                fit((1, 1, 1), [sample])
        with self.assertRaises(ValueError):
            fit((1, 1, 1), []).predict(0, -1, 0)


if __name__ == '__main__':
    unittest.main()
