"""把 N 个房间副本（围墙+中心障碍）合并烘焙成一个 USD 网格文件。

布局与 Isaac Sim GridCloner 的 env 原点公式一致（已读源码核对）：
  num_per_row = int(sqrt(N)); rows = ceil(N/num_per_row); cols = ceil(N/rows)
  env i: row=i//cols, col=i%cols -> x = 0.5*spacing*(rows-1) - row*spacing
                                  y = col*spacing - 0.5*spacing*(cols-1)

不用 trimesh（它会拖出 scipy/numpy 版本地狱），手写盒子网格即可。
输出 USD 含单一 mesh prim /Rooms（含地面板，因为 spawn_ground_plane 要连
NVIDIA 资产服务器而本机拉不通），供 GPU RayCaster 光追 + PhysX 碰撞。
"""

import numpy as np

ROOM_HALF = 3.0
WALL_H = 2.5
WALL_T = 0.1
OBSTACLE_SIZE = 0.4

# 单位立方体（中心原点，边长 1）的 8 顶点 12 三角面
_CUBE_V = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
_CUBE_F = np.array([
    (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),   # z- / z+
    (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),   # y- / y+
    (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),   # x- / x+
], dtype=np.int64)


def _box(center, size):
    v = _CUBE_V * np.asarray(size) + np.asarray(center)
    return v, _CUBE_F


def room_mesh():
    verts, faces = [], []
    boxes = [
        ((0, ROOM_HALF, WALL_H / 2), (2 * ROOM_HALF + 2 * WALL_T, WALL_T, WALL_H)),
        ((0, -ROOM_HALF, WALL_H / 2), (2 * ROOM_HALF + 2 * WALL_T, WALL_T, WALL_H)),
        ((ROOM_HALF, 0, WALL_H / 2), (WALL_T, 2 * ROOM_HALF, WALL_H)),
        ((-ROOM_HALF, 0, WALL_H / 2), (WALL_T, 2 * ROOM_HALF, WALL_H)),
        ((0, 0, OBSTACLE_SIZE / 2), (OBSTACLE_SIZE,) * 3),
    ]
    offset = 0
    for center, size in boxes:
        v, f = _box(center, size)
        verts.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.vstack(verts), np.vstack(faces)


def grid_origins(num_envs: int, spacing: float):
    """与 GridCloner.get_clone_transforms 逐字节一致的公式。"""
    num_per_row = int(np.sqrt(num_envs))
    num_rows = int(np.ceil(num_envs / num_per_row))
    num_cols = int(np.ceil(num_envs / num_rows))
    row_offset = 0.5 * spacing * (num_rows - 1)
    col_offset = 0.5 * spacing * (num_cols - 1)
    return [(row_offset - (i // num_cols) * spacing, (i % num_cols) * spacing - col_offset)
            for i in range(num_envs)]


def merged_room_arrays(num_envs: int, spacing: float):
    """返回合并后的 (vertices, faces)：地面板 + N 个房间副本。"""
    base_v, base_f = room_mesh()
    verts, faces = [], []
    offset = 0
    # 地面板：盖住整个 env 网格再留余量
    grid_span = spacing * (int(np.ceil(np.sqrt(num_envs))) + 1)
    gv, gf = _box((0, 0, -0.05), (grid_span * 2, grid_span * 2, 0.1))
    verts.append(gv)
    faces.append(gf + offset)
    offset += len(gv)
    for ox, oy in grid_origins(num_envs, spacing):
        verts.append(base_v + np.array([ox, oy, 0.0]))
        faces.append(base_f + offset)
        offset += len(base_v)
    return np.vstack(verts), np.vstack(faces)


def build_room_prim(stage, num_envs: int, spacing: float, prim_path: str = "/World/Rooms"):
    """直接在活动 stage 上创建合并网格 prim（含碰撞）。

    不走 USD 文件 + spawner 的路线——那条路会多嵌套一层 prim（/World/Rooms/Rooms），
    RayCaster 按路径找不到。直接写 stage 最确定。
    """
    v, f = merged_room_arrays(num_envs, spacing)

    from pxr import UsdGeom, UsdPhysics

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr([tuple(p) for p in v])
    mesh.CreateFaceVertexCountsAttr([3] * len(f))
    mesh.CreateFaceVertexIndicesAttr([int(i) for i in f.reshape(-1)])
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim)
    print(f"[make_room_mesh] {num_envs} 个房间合并网格已写入 {prim_path} "
          f"({len(v)} 顶点, {len(f)} 面)")
    return prim


if __name__ == "__main__":
    import sys

    build_room_usd(int(sys.argv[1]), float(sys.argv[2]), sys.argv[3])
