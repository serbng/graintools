import numpy as np
import pytest
from numba.typed import List

from graintools.segmentation.tracking import track_one_peak, track_positions, to_numba_list


def _make_numba_dataset(arrays):
    """Helper: convert a list of plain numpy arrays to a numba.typed.List."""
    return to_numba_list(arrays)


class TestTrackOnePeak:
    def test_single_image_single_match(self):
        dataset = _make_numba_dataset([
            np.array([[10.0, 20.0, 100.0]])
        ])
        result = track_one_peak(dataset, 10.0, 20.0, tol=1.0, use_intensity=False)
        assert result.shape == (1, 4)  # image_index + 3 columns
        assert result[0, 0] == 0      # image index
        np.testing.assert_allclose(result[0, 1:], [10.0, 20.0, 100.0])

    def test_no_match(self):
        dataset = _make_numba_dataset([
            np.array([[10.0, 20.0, 100.0]])
        ])
        result = track_one_peak(dataset, 50.0, 60.0, tol=1.0, use_intensity=False)
        assert result.shape[0] == 0

    def test_tracks_across_multiple_images(self):
        # Same peak at slightly different positions in 3 images
        dataset = _make_numba_dataset([
            np.array([[10.0, 20.0, 100.0]]),
            np.array([[10.2, 20.1, 105.0]]),
            np.array([[10.1, 19.9, 98.0]]),
        ])
        result = track_one_peak(dataset, 10.0, 20.0, tol=1.0, use_intensity=False)
        assert result.shape[0] == 3
        # Image indices should be 0, 1, 2
        np.testing.assert_array_equal(result[:, 0], [0, 1, 2])

    def test_skips_empty_image(self):
        dataset = _make_numba_dataset([
            np.array([[10.0, 20.0, 100.0]]),
            np.zeros((0, 3)),  # empty image
            np.array([[10.1, 20.1, 100.0]]),
        ])
        result = track_one_peak(dataset, 10.0, 20.0, tol=1.0, use_intensity=False)
        assert result.shape[0] == 2
        np.testing.assert_array_equal(result[:, 0], [0, 2])

    def test_multiple_candidates_picks_closest(self):
        # Two peaks in the same image, both within tolerance
        dataset = _make_numba_dataset([
            np.array([[10.0, 20.0, 100.0],
                      [10.8, 20.8, 200.0]])
        ])
        result = track_one_peak(dataset, 10.0, 20.0, tol=2.0, use_intensity=False)
        assert result.shape[0] == 1
        # Should pick the closer one (10.0, 20.0)
        np.testing.assert_allclose(result[0, 1], 10.0)

    def test_multiple_candidates_intensity_disambiguation(self):
        # First image establishes intensity ~100, second image has two candidates
        dataset = _make_numba_dataset([
            np.array([[10.0, 20.0, 100.0]]),
            np.array([[10.0, 20.0, 500.0],   # far in intensity
                      [10.2, 20.2, 105.0]])   # close in intensity
        ])
        result = track_one_peak(dataset, 10.0, 20.0, tol=1.0, use_intensity=True)
        assert result.shape[0] == 2
        # In image 1, the peak with I=105 should be chosen (closest to I_prev=100)
        np.testing.assert_allclose(result[1, 3], 105.0)


class TestTrackPositions:
    def _make_dataset(self):
        """Two distinct peaks across 20 images with small jitter."""
        rng = np.random.default_rng(42)
        peak_a = np.array([100.0, 200.0, 500.0])
        peak_b = np.array([400.0, 600.0, 300.0])
        dataset = []
        for _ in range(20):
            jitter_a = rng.normal(scale=0.2, size=3)
            jitter_b = rng.normal(scale=0.2, size=3)
            dataset.append(np.array([peak_a + jitter_a,
                                     peak_b + jitter_b]))
        return dataset

    def test_returns_one_family_per_lut_entry(self):
        dataset = self._make_dataset()
        LUT = np.array([[100.0, 200.0],
                        [400.0, 600.0]])
        families = track_positions(dataset, LUT, tol=2.0, workers=1,
                                   chunksize=10, quiet=True)
        assert len(families) == 2

    def test_all_images_matched(self):
        dataset = self._make_dataset()
        LUT = np.array([[100.0, 200.0]])
        families = track_positions(dataset, LUT, tol=2.0, workers=1,
                                   chunksize=10, quiet=True)
        # Peak A should be found in all 20 images
        assert families[0].shape[0] == 20

    def test_no_match_returns_empty(self):
        dataset = self._make_dataset()
        LUT = np.array([[999.0, 999.0]])
        families = track_positions(dataset, LUT, tol=1.0, workers=1,
                                   chunksize=10, quiet=True)
        assert families[0].shape[0] == 0
