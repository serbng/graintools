import numpy as np
import pytest
import tempfile
import os

from graintools.segmentation.result import (
    families_largest_cc, grain_contour_and_pattern,
    build, write_toh5, read_fromh5
)


def _make_spot_family(image_indices, num_cols=3):
    """Helper: create a spot family with given image indices.

    Each row is [image_index, x, y] with x=10, y=20 (constant).
    """
    N = len(image_indices)
    family = np.zeros((N, num_cols + 1), dtype=np.float64)
    family[:, 0] = image_indices
    family[:, 1] = 10.0   # x
    family[:, 2] = 20.0   # y
    family[:, 3] = 100.0  # intensity
    return family


class TestFamiliesLargestCC:
    def test_removes_disconnected_entries(self):
        # Shape 5x5. Main region: indices 0-4 (row 0), isolated: index 24
        indices = [0, 1, 2, 3, 4, 24]
        family = _make_spot_family(indices)
        result = families_largest_cc([family], shape=(5, 5))
        # Index 24 should be removed (isolated pixel at [4,4])
        assert result[0].shape[0] == 5
        np.testing.assert_array_equal(result[0][:, 0], [0, 1, 2, 3, 4])

    def test_empty_family_unchanged(self):
        family = np.zeros((0, 4), dtype=np.float64)
        result = families_largest_cc([family], shape=(5, 5))
        assert result[0].shape[0] == 0


class TestGrainContourAndPattern:
    def test_single_family(self):
        family = _make_spot_family([0, 1, 2, 3, 4])
        contour, pattern = grain_contour_and_pattern([family], shape=(5, 5))
        assert contour.shape == (5, 5)
        assert contour.sum() == 5
        assert pattern.shape[0] >= 1

    def test_empty_list(self):
        contour, pattern = grain_contour_and_pattern([], shape=(5, 5))
        assert contour.size == 0

    def test_two_families_merge(self):
        # Two families with overlapping image indices
        f1 = _make_spot_family([0, 1, 2])
        f2 = _make_spot_family([1, 2, 3])
        contour, pattern = grain_contour_and_pattern([f1, f2], shape=(2, 3))
        # Unique indices: 0, 1, 2, 3 -> 4 pixels
        assert contour.sum() == 4


class TestBuild:
    def test_basic(self):
        f1 = _make_spot_family([0, 1, 2])
        f2 = _make_spot_family([3, 4, 5])
        f3 = _make_spot_family([0, 1, 2])  # same as f1

        spot_families = [f1, f2, f3]
        matching_indices = [[0, 2], [1]]  # f1 and f3 match, f2 is separate

        result = build(spot_families, matching_indices, shape=(2, 3),
                       keep_largest_cc=False, workers=1)
        assert len(result) == 2
        # Each result is a (contour, pattern) tuple
        assert result[0][0].shape == (2, 3)
        assert result[1][0].shape == (2, 3)


class TestH5IO:
    def test_roundtrip(self):
        contour1 = np.array([[1, 1, 0], [0, 0, 0]], dtype=np.uint8)
        pattern1 = np.array([[10.0, 20.0, 100.0]])
        contour2 = np.array([[0, 0, 0], [0, 1, 1]], dtype=np.uint8)
        pattern2 = np.array([[30.0, 40.0, 200.0],
                             [50.0, 60.0, 300.0]])

        original = [(contour1, pattern1), (contour2, pattern2)]

        with tempfile.NamedTemporaryFile(suffix='.h5', delete=False) as f:
            h5path = f.name

        try:
            write_toh5(h5path, original)
            loaded = read_fromh5(h5path)

            assert len(loaded) == 2
            for (c_orig, p_orig), (c_load, p_load) in zip(original, loaded):
                np.testing.assert_array_equal(c_load, c_orig)
                np.testing.assert_array_equal(p_load, p_orig)
        finally:
            os.unlink(h5path)

    def test_missing_dataset_raises(self):
        with tempfile.NamedTemporaryFile(suffix='.h5', delete=False) as f:
            h5path = f.name

        try:
            import h5py
            with h5py.File(h5path, "w") as h5f:
                group = h5f.create_group("grain0000")
                group.create_dataset("contour", data=np.zeros((2, 2)))
                # 'pattern' is missing

            with pytest.raises(KeyError):
                read_fromh5(h5path)
        finally:
            os.unlink(h5path)
