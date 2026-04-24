import numpy as np
import pytest
from graintools.segmentation.amaps import (
    to_binary_image, get_largest_cc, bounding_box, bboxes_overlap
)


class TestToBinaryImage:
    def test_basic_row_major(self):
        result = to_binary_image(np.array([3, 5, 7, 8]), (3, 4))
        expected = np.array([[0, 0, 0, 1],
                             [0, 1, 0, 1],
                             [1, 0, 0, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_column_major(self):
        result = to_binary_image(np.array([3, 5, 7, 8]), (3, 4), order='F')
        expected = np.array([[0, 1, 0, 0],
                             [0, 0, 1, 0],
                             [0, 1, 1, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_empty_indices(self):
        result = to_binary_image(np.array([], dtype=np.uint64), (3, 4))
        assert result.sum() == 0
        assert result.shape == (3, 4)


class TestGetLargestCC:
    def test_single_component(self):
        image = np.array([[0, 0, 0],
                          [0, 1, 1],
                          [0, 1, 0]], dtype=np.uint8)
        result = get_largest_cc(image)
        np.testing.assert_array_equal(result, image)

    def test_two_components_keeps_larger(self):
        image = np.array([[1, 0, 0, 0],
                          [0, 0, 0, 0],
                          [0, 0, 1, 1],
                          [0, 0, 1, 1]], dtype=np.uint8)
        result = get_largest_cc(image)
        expected = np.array([[0, 0, 0, 0],
                             [0, 0, 0, 0],
                             [0, 0, 1, 1],
                             [0, 0, 1, 1]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_more_than_half_filled(self):
        # scipy.ndimage.label correctly treats background as label 0,
        # so no special case needed for large grains
        image = np.array([[1, 1, 1],
                          [1, 1, 1],
                          [0, 0, 0]], dtype=np.uint8)
        result = get_largest_cc(image)
        np.testing.assert_array_equal(result, image)

    def test_large_grain_with_spurious_pixel(self):
        # Grain covers most of the image, with one isolated pixel elsewhere.
        # The spurious pixel must not be diagonally adjacent to the grain,
        # otherwise 8-connectivity treats them as one component.
        image = np.array([[1, 1, 1, 0, 0],
                          [1, 1, 1, 0, 0],
                          [1, 1, 1, 0, 0],
                          [0, 0, 0, 0, 0],
                          [0, 0, 0, 0, 1]], dtype=np.uint8)
        result = get_largest_cc(image)
        expected = np.array([[1, 1, 1, 0, 0],
                             [1, 1, 1, 0, 0],
                             [1, 1, 1, 0, 0],
                             [0, 0, 0, 0, 0],
                             [0, 0, 0, 0, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_all_zeros(self):
        image = np.zeros((4, 4), dtype=np.uint8)
        result = get_largest_cc(image)
        np.testing.assert_array_equal(result, image)

    def test_diagonal_connected_8connectivity(self):
        # With 8-connectivity, diagonal pixels are connected
        image = np.array([[1, 0],
                          [0, 1]], dtype=np.uint8)
        result = get_largest_cc(image)
        np.testing.assert_array_equal(result, image)


class TestBoundingBox:
    def test_single_image(self):
        image = np.array([[0, 0, 0, 0],
                          [0, 1, 1, 0],
                          [0, 1, 0, 0],
                          [0, 0, 0, 0]], dtype=np.uint8)
        result = bounding_box(image)
        np.testing.assert_array_equal(result, [1, 2, 1, 2])

    def test_single_image_full(self):
        image = np.ones((3, 5), dtype=np.uint8)
        result = bounding_box(image)
        np.testing.assert_array_equal(result, [0, 2, 0, 4])

    def test_single_pixel(self):
        image = np.zeros((4, 4), dtype=np.uint8)
        image[2, 3] = 1
        result = bounding_box(image)
        np.testing.assert_array_equal(result, [2, 2, 3, 3])

    def test_single_image_empty(self):
        image = np.zeros((3, 3), dtype=np.uint8)
        assert bounding_box(image) is None

    def test_stack(self):
        img1 = np.zeros((5, 5), dtype=np.uint8)
        img1[1:3, 1:4] = 1  # bbox [1, 2, 1, 3]

        img2 = np.zeros((5, 5), dtype=np.uint8)
        img2[0, 0] = 1
        img2[4, 4] = 1  # bbox [0, 4, 0, 4]

        img3 = np.zeros((5, 5), dtype=np.uint8)  # empty -> [-1, -1, -1, -1]

        stack = np.array([img1, img2, img3], dtype=np.uint8)
        result = bounding_box(stack)

        assert result.shape == (3, 4)
        np.testing.assert_array_equal(result[0], [1, 2, 1, 3])
        np.testing.assert_array_equal(result[1], [0, 4, 0, 4])
        np.testing.assert_array_equal(result[2], [-1, -1, -1, -1])


class TestBboxesOverlap:
    def test_single_overlapping(self):
        b1 = np.array([0, 5, 0, 5], dtype=np.int32)
        b2 = np.array([3, 8, 3, 8], dtype=np.int32)
        assert bboxes_overlap(b1, b2) is True

    def test_single_non_overlapping_rows(self):
        b1 = np.array([0, 2, 0, 5], dtype=np.int32)
        b2 = np.array([3, 5, 0, 5], dtype=np.int32)
        assert bboxes_overlap(b1, b2) is False

    def test_single_non_overlapping_cols(self):
        b1 = np.array([0, 5, 0, 2], dtype=np.int32)
        b2 = np.array([0, 5, 3, 5], dtype=np.int32)
        assert bboxes_overlap(b1, b2) is False

    def test_single_touching_edge(self):
        b1 = np.array([0, 3, 0, 3], dtype=np.int32)
        b2 = np.array([3, 5, 3, 5], dtype=np.int32)
        assert bboxes_overlap(b1, b2) is True

    def test_single_contained(self):
        b1 = np.array([2, 4, 2, 4], dtype=np.int32)
        b2 = np.array([0, 6, 0, 6], dtype=np.int32)
        assert bboxes_overlap(b1, b2) is True

    def test_vectorized(self):
        b1 = np.array([2, 5, 2, 5], dtype=np.int32)
        b2 = np.array([[0, 3, 0, 3],    # overlaps
                        [6, 8, 6, 8],    # no overlap
                        [4, 7, 4, 7]],   # overlaps
                       dtype=np.int32)
        result = bboxes_overlap(b1, b2)
        np.testing.assert_array_equal(result, [True, False, True])
