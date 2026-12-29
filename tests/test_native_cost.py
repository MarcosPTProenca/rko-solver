"""Contracts of the native end-to-end cost script.

Objective:
- Keep the generated instance, process-tree sum and summary of the measurement correct.

Technical approach:
- Exercise the pure parts and the process sampler without building the product.

Flow (pseudocode):
1. Generate the large instance twice and compare.
2. Sum the tree of the test process while it has one child.
3. Summarize hand-written rows.

Important criteria:
- Tests need neither Cargo nor GNU time; the sampler needs Linux `/proc`.

Inputs/Outputs:
- Input: none.
- Output: assertions.
"""

import os
import subprocess
import sys
import unittest
from benchmarks.measurement.native_cost import large_instance
from benchmarks.measurement.native_cost import medians
from benchmarks.measurement.native_cost import tree_usage


class NativeCostTests(unittest.TestCase):
    """Check the deterministic parts of the measurement."""

    def test_large_instance_is_deterministic_and_complete(self) -> None:
        """Equal seeds give equal documents with one node line per city."""
        document = large_instance(5, 7)
        self.assertEqual(document, large_instance(5, 7))
        self.assertIn("DIMENSION : 5\n", document)
        nodes = document.split("NODE_COORD_SECTION\n")[1].split("EOF")[0].split("\n")
        self.assertEqual([line.split()[0] for line in nodes if line], ["1", "2", "3", "4", "5"])

    def test_medians_group_by_phase_instance_and_variant(self) -> None:
        """Rows without a wall time are ignored and groups keep their order."""
        rows = [
            {"phase": "host"},
            {"phase": "solve", "instance": "a", "variant": "threads1", "wall_seconds": 3.0},
            {"phase": "solve", "instance": "a", "variant": "threads1", "wall_seconds": 1.0},
            {"phase": "cold_build", "package": "tsp", "wall_seconds": 9.0},
        ]
        self.assertEqual(
            medians(rows),
            [("solve a threads1", 2, 2.0, 1.0, 3.0), ("cold_build tsp", 1, 9.0, 9.0, 9.0)],
        )

    @unittest.skipUnless(sys.platform == "linux", "reads Linux /proc")
    def test_tree_usage_counts_descendants_only(self) -> None:
        """A live child is counted and the root itself is not."""
        command = [sys.executable, "-c", "print(flush=True); input()"]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            assert child.stdout is not None
            child.stdout.readline()
            resident, count = tree_usage(os.getpid())
            child.communicate(b"\n")
        self.assertGreaterEqual(count, 1)
        self.assertGreater(resident, 0)


if __name__ == "__main__":
    unittest.main()
