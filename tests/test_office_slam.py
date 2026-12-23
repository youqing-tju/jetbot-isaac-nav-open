import numpy as np

from office_slam.scan_mask import mask_ranges, ray_intersects_aabb
from office_slam.compare_maps import compare_occupancy


def test_ray_intersects_aabb_uses_two_dimensional_slab_test():
    box = (1.0, -0.1, 2.0, 0.1)

    assert ray_intersects_aabb((0.0, 0.0), 0.0, box) is True
    assert ray_intersects_aabb((0.0, 0.0), np.pi / 2, box) is False
    assert ray_intersects_aabb((1.5, 0.0), 0.0, box) is True


def test_mask_ranges_changes_only_rays_intersecting_cart_region():
    ranges = [3.0, 1.5, 4.0]
    angles = [0.0, 0.0, np.pi / 2]
    box = (1.0, -0.1, 2.0, 0.1)

    masked = mask_ranges(ranges, angles, (0.0, 0.0), box)

    assert np.isinf(masked[0])
    assert np.isinf(masked[1])
    assert masked[2] == 4.0


def test_compare_occupancy_reports_dynamic_and_static_differences():
    reference = np.array([[False, True], [False, False]])
    dynamic = np.array([[False, True], [True, False]])
    masked = np.array([[False, True], [False, False]])

    dynamic_metrics = compare_occupancy(reference, dynamic)
    masked_metrics = compare_occupancy(reference, masked)

    assert dynamic_metrics["extra_occupied"] == 1
    assert dynamic_metrics["missing_occupied"] == 0
    assert dynamic_metrics["changed_cells"] == 1
    assert masked_metrics["changed_cells"] == 0
