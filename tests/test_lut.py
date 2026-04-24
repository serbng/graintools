import numpy as np
import pytest
from graintools.segmentation.lut import _remove_duplicates, _merge_chunks, buildLUT


class TestRemoveDuplicates:
    def test_empty_input(self):
        peaks = np.zeros((0, 2))
        result = _remove_duplicates(peaks, tol=1.0)
        assert result.shape == (0, 2)

    def test_single_peak(self):
        peaks = np.array([[10.0, 20.0]])
        result = _remove_duplicates(peaks, tol=1.0)
        assert result.shape == (1, 2)
        np.testing.assert_array_equal(result, peaks)

    def test_two_close_peaks_are_merged(self):
        peaks = np.array([[10.0, 20.0],
                          [10.5, 20.5]])
        result = _remove_duplicates(peaks, tol=1.0)
        assert result.shape == (1, 2)
        np.testing.assert_allclose(result[0], [10.25, 20.25])

    def test_two_distant_peaks_are_kept(self):
        peaks = np.array([[10.0, 20.0],
                          [50.0, 60.0]])
        result = _remove_duplicates(peaks, tol=1.0)
        assert result.shape == (2, 2)

    def test_cluster_of_three(self):
        # Three peaks within tol of each other -> one merged position
        peaks = np.array([[10.0, 10.0],
                          [10.3, 10.3],
                          [10.6, 10.6]])
        result = _remove_duplicates(peaks, tol=1.0)
        assert result.shape == (1, 2)
        np.testing.assert_allclose(result[0], peaks.mean(axis=0))


class TestMergeChunks:
    def test_merge_into_empty(self):
        existing = np.zeros((0, 2))
        new = np.array([[1.0, 2.0], [3.0, 4.0]])
        result = _merge_chunks(existing, new, tol=1.0)
        np.testing.assert_array_equal(result, new)

    def test_merge_empty_chunk(self):
        existing = np.array([[1.0, 2.0]])
        new = np.zeros((0, 2))
        result = _merge_chunks(existing, new, tol=1.0)
        np.testing.assert_array_equal(result, existing)

    def test_duplicate_not_added(self):
        existing = np.array([[10.0, 20.0]])
        new = np.array([[10.3, 20.3]])
        result = _merge_chunks(existing, new, tol=1.0)
        assert result.shape == (1, 2)
        np.testing.assert_array_equal(result, existing)

    def test_new_peak_added(self):
        existing = np.array([[10.0, 20.0]])
        new = np.array([[50.0, 60.0]])
        result = _merge_chunks(existing, new, tol=1.0)
        assert result.shape == (2, 2)

    def test_mixed_new_and_duplicate(self):
        existing = np.array([[10.0, 20.0]])
        new = np.array([[10.2, 20.2],   # duplicate
                        [50.0, 60.0]])   # new
        result = _merge_chunks(existing, new, tol=1.0)
        assert result.shape == (2, 2)


class TestBuildLUT:
    def _make_dataset(self, positions_per_grain, num_images):
        """Create a synthetic dataset where the same peak positions repeat
        across multiple images with small random jitter."""
        rng = np.random.default_rng(42)
        dataset = []
        for _ in range(num_images):
            peaks_list = []
            for pos in positions_per_grain:
                jittered = pos + rng.normal(scale=0.3, size=2)
                peaks_list.append(jittered)
            dataset.append(np.array(peaks_list))
        return dataset

    def test_recovers_known_positions(self):
        # Two well-separated peaks repeated across 50 images with jitter
        true_positions = np.array([[100.0, 200.0],
                                   [500.0, 600.0]])
        dataset = self._make_dataset(true_positions, num_images=50)
        LUT = buildLUT(dataset, tol=3.0, chunksize=10, workers=2, quiet=True)

        assert LUT.shape[0] == 2
        # Each LUT entry should be close to one of the true positions
        for true_pos in true_positions:
            distances = np.linalg.norm(LUT - true_pos, axis=1)
            assert distances.min() < 1.0

    def test_shape_grid_chunking(self):
        # 5x10 grid = 50 images, same two peaks
        true_positions = np.array([[100.0, 200.0],
                                   [500.0, 600.0]])
        dataset = self._make_dataset(true_positions, num_images=50)
        LUT = buildLUT(dataset, shape=(5, 10), tol=3.0, chunksize=25,
                        workers=2, quiet=True)
        assert LUT.shape[0] == 2

    def test_shape_mismatch_raises(self):
        dataset = [np.array([[1.0, 2.0]])] * 10
        with pytest.raises(IndexError):
            buildLUT(dataset, shape=(3, 4), tol=1.0)

    def test_quiet_suppresses_output(self, capsys):
        dataset = [np.array([[1.0, 2.0]])] * 10
        buildLUT(dataset, tol=1.0, chunksize=5, workers=1, quiet=True)
        captured = capsys.readouterr()
        assert captured.out == ""
