import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import zarr

from scripts.transfer.h5_to_zarr import EVENT_SHAPE, convert_events
from scripts.transfer.precompute_latents import encode_events


class TransferTest(unittest.TestCase):
    def test_parallel_batches_keep_file_order_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            year = root / "vil" / "2019"
            year.mkdir(parents=True)
            for number, ids in enumerate(([b"R1", b"R2"], [b"R2", b"R3", b"R4"])):
                with h5py.File(year / f"RANDOMEVENTS_{number}.h5", "w") as file:
                    file.create_dataset("id", data=ids)
                    vil = file.create_dataset("vil", (len(ids), *EVENT_SHAPE), dtype="uint8")
                    vil[:, 0, 0, 0] = np.arange(len(ids)) + 2 * number + 1
            output = root / "result"
            convert_events(root / "vil", output, "random", batch_size=1, limit_events=4, workers=2)
            ids = zarr.open_array(str(output / "ids.zarr"), mode="r")
            data = zarr.open_array(str(output / "data.zarr"), mode="r")
            self.assertEqual(ids[:].tolist(), ["R1", "R2", "R2", "R3"])
            self.assertEqual(data[:, 0, 0, 0].tolist(), [1, 2, 3, 4])

    def test_uneven_shards_match_filtered_input_and_mask_255(self):
        def encode(batch):
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: batch))

        source = np.arange(21, dtype=np.uint8).reshape(7, 1, 1, 3)
        source[2, 0, 0, 1] = 255
        selected = [0, 2, 3, 5, 6]
        result = np.full((len(selected), 3, 1, 1, 1), np.nan, dtype=np.float32)
        for rank in (2, 0, 1):
            encode_events(source, selected, result, SimpleNamespace(encode=encode), "cpu",
                          batch_size=2, rank=rank, workers=3)
        expected = source[selected, 0, 0].astype(np.float32)
        expected[expected == 255] = 0
        np.testing.assert_array_equal(result[:, :, 0, 0, 0], expected / 255.0)
