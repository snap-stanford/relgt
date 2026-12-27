import random
import tempfile
import unittest
from multiprocessing.dummy import Pool as ThreadPool
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import torch
from torch_geometric.data import HeteroData

import utils


class TemporalSamplingTest(unittest.TestCase):
    def setUp(self):
        # Exercise the worker and HDF5 writer without starting subprocesses.
        self.addCleanup(random.setstate, random.getstate())
        self.enterContext(patch.object(utils, "Pool", ThreadPool))
        self.enterContext(patch.object(utils, "GLOBAL_ADJ", None))
        self.enterContext(patch.object(utils, "GLOBAL_ALL_NODES", None))

    def test_repeated_entity_keeps_each_rows_history(self):
        day = 86400
        graph = HeteroData()
        graph["user"].num_nodes = 1
        graph["event"].num_nodes = 2
        graph["event"].time = torch.tensor([day, 3 * day])
        graph["user", "has", "event"].edge_index = torch.tensor([[0, 0], [0, 1]])
        # The middle row must not borrow the later event or its relative age.
        inputs = SimpleNamespace(
            nodes=("user", torch.tensor([0, 0, 0])),
            time=torch.tensor([4, 2, 5]) * day,
            target=None,
        )
        task = SimpleNamespace(get_table=lambda split: None)
        self.enterContext(patch.object(utils, "get_node_train_table_input", return_value=inputs))
        with tempfile.TemporaryDirectory() as directory:
            tokens = utils.RelGTTokens(
                graph, task, K=3, num_workers=1, precomputed_dir=directory
            )
            with h5py.File(tokens.precomputed_path, "r") as cache:
                for row, expected in enumerate([
                    [(0, 3), (1, 1)], [(0, 1), (0, 1)], [(0, 4), (1, 2)]
                ]):
                    actual = zip(cache["indices"][row, 1:], cache["times"][row, 1:])
                    self.assertEqual(sorted(actual), expected)

    def test_old_entity_keyed_cache_is_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            tokens = utils.RelGTTokens.__new__(utils.RelGTTokens)
            tokens.K, tokens.split, tokens.precomputed_dir = 3, "train", directory
            old_path = Path(directory) / "3" / "train.h5"
            self.assertNotEqual(Path(tokens._construct_precomputed_path()), old_path)

    def test_fallback_respects_seed_time_and_keeps_original_node_ids(self):
        graph = HeteroData()
        graph["user"].num_nodes = 1
        graph["event"].num_nodes = 3
        graph["event"].time = torch.tensor([6, 2, 1])
        nodes = ("user", torch.tensor([0]))
        # Exercise the original dictionary interface on an isolated user.
        samples = utils.local_nodes_hetero(graph, 4, nodes, torch.tensor([2]), num_workers=1)
        tokens, _ = samples["user"][0]
        self.assertEqual(
            sorted((nt, idx) for nt, idx, *_ in tokens[1:]),
            [("event", 1), ("event", 2), ("user", 0)],
        )

        # Only the timeless user is visible here. Repetition is allowed.
        samples = utils.local_nodes_hetero(graph, 5, nodes, torch.tensor([0]), num_workers=1)
        tokens, _ = samples["user"][0]
        self.assertEqual([t[:2] for t in tokens[1:]], [("user", 0)] * 4)


if __name__ == "__main__":
    unittest.main()
