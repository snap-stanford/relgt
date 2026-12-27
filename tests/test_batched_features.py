import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import torch
from torch_geometric.data import HeteroData

from utils import RelGTTokens


class CountingFrame:
    def __init__(self, values):
        self.values = torch.tensor(values)
        self.reads = 0

    def __getitem__(self, index):
        self.reads += 1
        return self.values[index]


class BatchedFeatureTest(unittest.TestCase):
    def test_collate_gathers_each_type_once(self):
        graph = HeteroData()
        graph["a"].num_nodes = graph["b"].num_nodes = 2
        graph["a"].tf = CountingFrame([10, 11])
        graph["b"].tf = CountingFrame([20, 21])
        inputs = SimpleNamespace(
            nodes=("a", torch.tensor([0, 1])), target=torch.tensor([1, 0])
        )
        task = SimpleNamespace(get_table=lambda split: None)
        self.enterContext(patch("utils.get_node_train_table_input", return_value=inputs))
        directory = self.enterContext(tempfile.TemporaryDirectory())
        options = dict(K=3, precomputed_dir=directory, precompute=False)
        default = RelGTTokens(graph, task, **options)
        with h5py.File(default.precomputed_path, "w") as f:
            f["types"] = [[0, 1, 1], [0, 0, 1]]
            f["indices"] = [[0, 1, 0], [1, 0, 1]]
            f["times"] = [[0., 1., 2.], [0., 1., 1.]]
            f["hops"] = [[0, 1, 2], [0, 1, 1]]
            f["edges_offsets"] = [0, 1, 1]
            f["edges"] = [[0], [1]]

        rows = [default[0], default[1]]
        self.assertEqual([int(t) for t in rows[0][0]["tfs"]], [10, 21, 20])
        expected = default.collate(rows)
        graph["a"].tf.reads = graph["b"].tf.reads = 0

        grouped = RelGTTokens(graph, task, materialize_tfs=False, **options)
        rows = [grouped[0], grouped[1]]
        self.assertNotIn("tfs", rows[0][0])
        actual = grouped.collate(rows)
        self.assertEqual((graph["a"].tf.reads, graph["b"].tf.reads), (1, 1))
        self.assertEqual(actual["grouped_indices"], {0: [0, 3, 4], 1: [1, 2, 5]})
        torch.testing.assert_close(actual["grouped_tfs"][1], torch.tensor([21, 20, 21]))
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
