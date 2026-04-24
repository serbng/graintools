import numpy as np
import pytest
from graintools.segmentation.matching import prepare_amaps, match_one_map, find_matches


def _make_amap(shape, rows_range, cols_range):
    """Helper: create a binary appearance map with ones in a rectangular region."""
    amap = np.zeros(shape, dtype=np.uint8)
    amap[rows_range[0]:rows_range[1], cols_range[0]:cols_range[1]] = 1
    return amap


class TestPrepareAmaps:
    def test_shapes_and_dtypes(self):
        amaps = [np.ones((5, 5), dtype=np.uint8),
                 np.zeros((5, 5), dtype=np.uint8)]
        flat, norms = prepare_amaps(amaps)
        assert flat.shape == (2, 25)
        assert flat.dtype == np.uint8
        assert norms.shape == (2,)
        assert norms.dtype == np.float32

    def test_norm_of_binary_map(self):
        amap = np.zeros((4, 4), dtype=np.uint8)
        amap[0:2, 0:2] = 1  # 4 pixels
        flat, norms = prepare_amaps([amap])
        np.testing.assert_allclose(norms[0], np.sqrt(4.0))


class TestMatchOneMap:
    def test_identical_maps_match(self):
        amap = _make_amap((10, 10), (2, 6), (2, 6))
        flat, norms = prepare_amaps([amap, amap])
        candidates = np.array([1], dtype=np.int64)
        mask = match_one_map(flat[0], flat, norms, np.float32(0.9), candidates)
        assert mask[0] == True

    def test_disjoint_maps_no_match(self):
        amap1 = _make_amap((10, 10), (0, 3), (0, 3))
        amap2 = _make_amap((10, 10), (7, 10), (7, 10))
        flat, norms = prepare_amaps([amap1, amap2])
        candidates = np.array([1], dtype=np.int64)
        mask = match_one_map(flat[0], flat, norms, np.float32(0.5), candidates)
        assert mask[0] == False

    def test_empty_map_no_match(self):
        amap1 = _make_amap((10, 10), (2, 6), (2, 6))
        amap2 = np.zeros((10, 10), dtype=np.uint8)
        flat, norms = prepare_amaps([amap1, amap2])
        candidates = np.array([1], dtype=np.int64)
        mask = match_one_map(flat[0], flat, norms, np.float32(0.1), candidates)
        assert mask[0] == False


class TestFindMatches:
    def test_identical_maps_grouped(self):
        amap = _make_amap((10, 10), (2, 6), (2, 6))
        amaps = [amap, amap.copy(), amap.copy()]
        result = find_matches(amaps, threshold=0.9, quiet=True)
        # All three should be in one cluster
        assert len(result) == 1
        assert sorted(result[0]) == [0, 1, 2]

    def test_disjoint_maps_separate_clusters(self):
        amap1 = _make_amap((10, 10), (0, 3), (0, 3))
        amap2 = _make_amap((10, 10), (7, 10), (7, 10))
        result = find_matches([amap1, amap2], threshold=0.5, quiet=True)
        # Each map should be its own cluster
        assert len(result) == 2

    def test_bounding_box_filter_skips_non_overlapping(self):
        # Three maps: two identical in top-left, one in bottom-right
        amap_a = _make_amap((20, 20), (0, 5), (0, 5))
        amap_b = _make_amap((20, 20), (0, 5), (0, 5))
        amap_c = _make_amap((20, 20), (15, 20), (15, 20))
        result = find_matches([amap_a, amap_b, amap_c], threshold=0.8,
                              quiet=True)
        # amap_a and amap_b cluster together, amap_c is separate
        assert len(result) == 2
        cluster_sizes = sorted([len(r) for r in result])
        assert cluster_sizes == [1, 2]

    def test_partial_overlap(self):
        # Two maps that partially overlap
        amap1 = _make_amap((10, 10), (0, 6), (0, 6))  # 36 pixels
        amap2 = _make_amap((10, 10), (2, 8), (2, 8))  # 36 pixels, overlaps 16
        # cosine = 16 / (sqrt(36)*sqrt(36)) = 16/36 ~ 0.44
        result = find_matches([amap1, amap2], threshold=0.3, quiet=True)
        assert len(result) == 1  # they match at low threshold

        result = find_matches([amap1, amap2], threshold=0.6, quiet=True)
        assert len(result) == 2  # they don't match at high threshold

    def test_empty_maps_do_not_crash(self):
        amap1 = _make_amap((10, 10), (2, 6), (2, 6))
        amap2 = np.zeros((10, 10), dtype=np.uint8)
        result = find_matches([amap1, amap2], threshold=0.5, quiet=True)
        # amap1 is its own cluster, amap2 is empty and gets skipped
        assert len(result) == 1
        assert result[0] == [0]
