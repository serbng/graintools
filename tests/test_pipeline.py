import numpy as np
import pytest
import tempfile
import os

from graintools.segmentation import Segmenter


def _make_dataset():
    """Create a synthetic dataset with two distinct grains.

    Grid is 6x6 = 36 images. Grain A occupies the top-left 3x3,
    grain B occupies the bottom-right 3x3. Each grain has two
    well-separated peaks on the detector.
    """
    rng = np.random.default_rng(42)
    shape = (6, 6)
    num_images = shape[0] * shape[1]

    # Grain A: peaks at ~(100, 200) and ~(300, 400)
    # Grain B: peaks at ~(500, 600) and ~(700, 800)
    grain_a_peaks = np.array([[100.0, 200.0, 500.0],
                               [300.0, 400.0, 300.0]])
    grain_b_peaks = np.array([[500.0, 600.0, 400.0],
                               [700.0, 800.0, 250.0]])

    dataset = []
    for img_idx in range(num_images):
        row = img_idx // shape[1]
        col = img_idx % shape[1]

        peaks = []
        # Grain A: top-left 3x3
        if row < 3 and col < 3:
            for p in grain_a_peaks:
                peaks.append(p + rng.normal(scale=0.3, size=3))
        # Grain B: bottom-right 3x3
        if row >= 3 and col >= 3:
            for p in grain_b_peaks:
                peaks.append(p + rng.normal(scale=0.3, size=3))

        if len(peaks) == 0:
            dataset.append(np.zeros((0, 3)))
        else:
            dataset.append(np.array(peaks))

    return dataset, shape


class TestSegmenter:
    def test_full_pipeline(self):
        dataset, shape = _make_dataset()
        seg = Segmenter(dataset, shape=shape, workers=1, quiet=True)

        seg.build_lut(tol=3.0, chunksize=10)
        assert seg.LUT is not None
        assert seg.LUT.shape[1] == 2

        seg.track(tol=4.0, chunksize=10)
        assert seg.spot_families is not None
        assert len(seg.spot_families) == len(seg.LUT)

        seg.build_amaps()
        assert seg.amaps is not None
        assert len(seg.amaps) == len(seg.LUT)
        assert seg.amaps[0].shape == shape

        seg.match(threshold=0.8)
        assert seg.matching_indices is not None
        assert len(seg.matching_indices) >= 2  # at least 2 grains

        seg.build_result(keep_largest_cc=True)
        assert seg.result is not None
        assert len(seg.result) >= 2

    def test_save_and_load(self):
        dataset, shape = _make_dataset()
        seg = Segmenter(dataset, shape=shape, workers=1, quiet=True)
        seg.build_lut(tol=3.0, chunksize=10)
        seg.track(tol=4.0, chunksize=10)
        seg.build_amaps()
        seg.match(threshold=0.8)
        seg.build_result()

        with tempfile.NamedTemporaryFile(suffix='.h5', delete=False) as f:
            h5path = f.name

        try:
            seg.save(h5path)
            loaded = Segmenter.load(h5path)
            assert len(loaded) == len(seg.result)
            for (c1, p1), (c2, p2) in zip(seg.result, loaded):
                np.testing.assert_array_equal(c1, c2)
                np.testing.assert_array_equal(p1, p2)
        finally:
            os.unlink(h5path)

    def test_step_ordering_enforced(self):
        dataset, shape = _make_dataset()
        seg = Segmenter(dataset, shape=shape, workers=1, quiet=True)

        with pytest.raises(RuntimeError, match="LUT not built"):
            seg.track()

        with pytest.raises(RuntimeError, match="Spot families not built"):
            seg.build_amaps()

        with pytest.raises(RuntimeError, match="Appearance maps not built"):
            seg.match()

        with pytest.raises(RuntimeError, match="Matching not done"):
            seg.build_result()

        with pytest.raises(RuntimeError, match="Result not built"):
            seg.save("dummy.h5")

    def test_quiet_propagates(self, capsys):
        dataset, shape = _make_dataset()
        seg = Segmenter(dataset, shape=shape, workers=1, quiet=True)
        seg.build_lut(tol=3.0, chunksize=10)
        seg.track(tol=4.0, chunksize=10)
        seg.build_amaps()
        seg.match(threshold=0.8)
        captured = capsys.readouterr()
        assert captured.out == ""
