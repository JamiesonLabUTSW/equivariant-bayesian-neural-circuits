"""Regression checks for the independent AIS reverse protocol."""

import unittest
from unittest.mock import patch

import dynamics_check as dynamics


class ReversePathTests(unittest.TestCase):
    def test_adjoint_and_protocol_order(self):
        # First step refreshes completely. Second step carries a nonzero
        # stationary current around 0 -> 1 -> 2 -> 0, so K_rev differs from K.
        first = [0.2, 0.3, 0.5]
        final = [0.5, 0.25, 0.25]
        cycle = [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
        paths = dynamics.reverse_paths([(first, [first] * 3), (final, cycle)])
        self.assertAlmostEqual(sum(paths.values()), 1)
        for (x, y, z), p in paths.items():
            # The final pair has the stationary flow at the second temperature.
            self.assertAlmostEqual(p, first[x] * final[y] * cycle[y][z])

    def test_wrong_reverse_mass_breaks_crooks(self):
        # Preserve normalization and the final marginal. Only the path law changes.
        original = dynamics.reverse_paths

        def corrupted(protocol):
            paths = original(protocol)
            a, b = (0, 0, 0, 0), (1, 0, 0, 0)
            paths[a], paths[b] = paths[b], paths[a]
            return paths

        with patch.object(dynamics, "reverse_paths", corrupted):
            with self.assertRaises(AssertionError):
                dynamics.check_ais(1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
