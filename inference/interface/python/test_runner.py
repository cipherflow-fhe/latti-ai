"""Run with PYTHONPATH pointing at the freshly built native binding."""

import tempfile
import unittest
import latti_inference as native


class RunnerBinding(unittest.TestCase):
    def test_runner_lifecycle_without_loaded_model(self):
        with tempfile.TemporaryDirectory() as root:
            runner = native.InferenceRunner(root, use_gpu=False, evaluation_directory=root)
            runner.release_device()
            runner.release_device()
            with self.assertRaises(RuntimeError):
                runner.load()
            runner.release_device()
        stats = native.runtime_memory_stats()
        self.assertGreater(stats['memory_limit'], 0)
        self.assertIn('heap_alloc', stats)


if __name__ == '__main__':
    unittest.main()
