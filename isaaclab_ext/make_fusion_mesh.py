"""Static collision/ray-cast mesh for lightweight RGB-D navigation rooms."""

import numpy as np

from isaaclab_ext.make_room_mesh import _box, grid_origins


ROOM_HALF_X = 4.8
ROOM_HALF_Y = 2.0
WALL_H = 1.2
WALL_T = 0.1
ENV_SPACING = 11.0


def fusion_room_mesh(interior=()):
    boxes = [
        ((0, ROOM_HALF_Y, WALL_H / 2), (2 * ROOM_HALF_X, WALL_T, WALL_H)),
        ((0, -ROOM_HALF_Y, WALL_H / 2), (2 * ROOM_HALF_X, WALL_T, WALL_H)),
        ((ROOM_HALF_X, 0, WALL_H / 2), (WALL_T, 2 * ROOM_HALF_Y, WALL_H)),
        ((-ROOM_HALF_X, 0, WALL_H / 2), (WALL_T, 2 * ROOM_HALF_Y, WALL_H)),
    ]
    boxes.extend(
        (((left + right) / 2, (bottom + top) / 2, WALL_H / 2),
         (right - left, top - bottom, WALL_H))
        for left, bottom, right, top in interior
    )
    vertices, faces = [], []
    offset = 0
    for center, size in boxes:
        vertex, face = _box(center, size)
        vertices.append(vertex)
        faces.append(face + offset)
        offset += len(vertex)
    return np.vstack(vertices), np.vstack(faces)


def build_fusion_room_prim(stage, num_envs: int, spacing: float = ENV_SPACING, *, slot_walls=None):
    """Create one static mesh containing all floors and walls."""
    from pxr import UsdGeom, UsdPhysics

    if slot_walls is not None and len(slot_walls) != num_envs:
        raise ValueError("Each Lab slot needs a wall layout")
    grid_span = spacing * (int(np.ceil(np.sqrt(num_envs))) + 1)
    ground_vertices, ground_faces = _box(
        (0, 0, -0.05), (grid_span * 2, grid_span * 2, 0.1)
    )
    vertices = [ground_vertices]
    faces = [ground_faces]
    offset = len(ground_vertices)
    prototypes = {}
    for index, (origin_x, origin_y) in enumerate(grid_origins(num_envs, spacing)):
        walls = tuple(tuple(wall) for wall in slot_walls[index]) if slot_walls is not None else ()
        if walls not in prototypes:
            prototypes[walls] = fusion_room_mesh(walls)
        base_vertices, base_faces = prototypes[walls]
        vertices.append(base_vertices + np.array([origin_x, origin_y, 0.0]))
        faces.append(base_faces + offset)
        offset += len(base_vertices)
    mesh = UsdGeom.Mesh.Define(stage, "/World/FusionRooms")
    mesh.CreatePointsAttr([tuple(point) for point in np.vstack(vertices)])
    stacked_faces = np.vstack(faces)
    mesh.CreateFaceVertexCountsAttr([3] * len(stacked_faces))
    mesh.CreateFaceVertexIndicesAttr([int(index) for index in stacked_faces.reshape(-1)])
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim)
    return prim
