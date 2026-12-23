import numpy as np

from nav2_office.build_map import rasterize_colliders


def test_rasterize_colliders_marks_boxes_and_preserves_world_origin():
    data = {
        "room_floor": {"min": [0.0, 0.0, -0.1], "max": [2.0, 1.0, 0.0]},
        "objects": [
            {"prim": "/World/Collision/Furniture/box_0000", "min": [0.4, 0.4, 0.0], "max": [0.6, 0.6, 0.5]},
            {"prim": "/World/Collision/Furniture/box_0001", "min": [1.4, 0.2, 0.0], "max": [1.6, 0.4, 0.5]},
        ],
    }

    occupied, origin, resolution = rasterize_colliders(data, resolution=0.1, margin=0.0)

    assert resolution == 0.1
    np.testing.assert_allclose(origin, [0.0, 0.0], atol=1e-9)
    assert occupied.shape == (10, 20)
    assert occupied[4:6, 4:6].all()
    assert occupied[2:4, 14:16].all()
    assert not occupied[0, 0]
