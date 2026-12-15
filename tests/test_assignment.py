"""Physics and identity checks. No event files or fitted models are required."""

import unittest
import numpy as np
from toprec.metrics import align, hits, keys, sorted_keys
from toprec.merged_graph.features import topology


class AssignmentTests(unittest.TestCase):
    def test_roles_and_masks(self):
        truth = np.tile([0, 1, 2, 3], (6, 1))
        mask = np.tile([True, True, True, True, True, False], (6, 1))
        pred = np.array(
            [
                [0, 2, 1, 3],  # W exchange
                [3, 1, 2, 0],  # b exchange
                [0, 1, 4, 3],  # extra jet
                [0, 1, 1, 3],  # repeated index
                [0, 1, 2, 5],  # padding
                [-1, 1, 2, 3],
            ]
        )
        legal, outcomes = hits(pred, truth, mask)
        np.testing.assert_array_equal(legal, [1, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(outcomes["full_assignment"], [1, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(outcomes["W_pair"], [1, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(outcomes["leptonic_b"], [1, 0, 1, 0, 0, 0])

    def test_assignment_space(self):
        for n in range(4, 11):
            table = topology(n)
            self.assertEqual(len(table), n * (n - 1) * (n - 2) * (n - 3) // 2)
            self.assertTrue((table[:, 1] < table[:, 2]).all())
            self.assertEqual(len(np.unique(table, axis=0)), len(table))
            self.assertTrue((np.diff(np.sort(table), axis=1) > 0).all())
            self.assertTrue(((table >= 0) & (table < n)).all())

    def test_event_identity(self):
        uuids = np.array([[1, 2, 3, 4], [1, 2, 3, 5], [1, 2, 3, 4]])
        entry = np.array([8, 8, 9])
        k = keys(uuids, entry)
        perm = np.array([2, 0, 1])
        index, _ = align(dict(source_uuid=uuids[perm], source_entry=entry[perm]), k)
        np.testing.assert_array_equal(perm[index], np.arange(3))
        with self.assertRaises(ValueError):
            sorted_keys(k[[0, 1, 0]])
        with self.assertRaises(ValueError):
            align(dict(source_uuid=uuids, source_entry=entry + 1), k)
