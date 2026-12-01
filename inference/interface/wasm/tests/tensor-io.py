"""Raw tensor input preserves bits, bounds allocations and rejects bad metadata."""

import copy
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from onnx import helper, TensorProto

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'tools'))
from prepare_split_onnx import load_inputs


class RawInputs(unittest.TestCase):
    def test_raw_input_preserves_float32_and_records_binary_load(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            values = np.array([1.25, -2, -0.0, np.nextafter(np.float32(1), np.float32(2))], '<f4')
            values.tofile(root / 'input.bin')
            model = helper.make_model(
                helper.make_graph([], 'raw', [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 4])], [])
            )
            entry = dict(
                name='input',
                file='input.bin',
                format='raw',
                dtype='float32',
                shape=[1, 4],
                axes=['N', 'F'],
                order='C',
                byte_order='little',
                bytes=16,
            )
            timings = {}
            feeds, metadata = load_inputs(model, [entry], root, timings=timings)
            np.testing.assert_array_equal(feeds['input'].view(np.uint32).ravel(), values.view(np.uint32))
            self.assertEqual(metadata['input']['sha256'], hashlib.sha256(values.tobytes()).hexdigest())
            self.assertEqual(timings.get('csvParseMs', 0), 0)
            self.assertGreaterEqual(timings['binaryLoadMs'], 0)
            for changes in [
                dict(bytes=20),
                dict(byte_order='big'),
                dict(order='F'),
                dict(dtype='float64'),
                dict(shape=[1, 5]),
                dict(file='../outside.bin'),
                dict(sha256='0' * 64),
            ]:
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    load_inputs(model, [{**entry, **changes}], root)
            (root / 'input.bin').write_bytes(values.tobytes()[:-1])
            with self.assertRaises(ValueError):
                load_inputs(model, [entry], root)
            np.array([1, 2, np.inf, 4], '<f4').tofile(root / 'input.bin')
            with self.assertRaises(ValueError):
                load_inputs(model, [entry], root)


if __name__ == '__main__':
    unittest.main()
