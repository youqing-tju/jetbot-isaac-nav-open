"""评测指标：纯 Python，本地可单测。

指标定义（对齐任务书 h) 条目）：
- success_rate       到达率
- collision_rate     碰撞率
- avg_path_length    成功局平均路径长度（m）
- avg_duration       成功局平均耗时（s）
- spl                Success weighted by Path Length，导航界标准综合指标
- smoothness         成功局平均 |Δω|（角速度变化率，越低越平滑）
- avg_min_clearance  全局平均最小激光距离（m，安全裕度）
"""

from dataclasses import dataclass, field


@dataclass
class EpisodeResult:
    success: bool
    collided: bool
    path_length: float          # 轨迹总长（m）
    duration: float             # 耗时（s）
    shortest_path: float        # 起终点直线距离（SPL 分母）
    min_clearance: float        # 本局最小激光距离（m）
    angular_jerks: list = field(default_factory=list)  # 每步 |Δω|


def aggregate(episodes) -> dict:
    n = len(episodes)
    if n == 0:
        raise ValueError("没有可聚合的 episode")
    succ = [e for e in episodes if e.success]

    spl = sum(
        (1.0 if e.success else 0.0) * e.shortest_path / max(e.path_length, e.shortest_path)
        for e in episodes
    ) / n

    jerks = [j for e in succ for j in e.angular_jerks]
    return {
        "episodes": n,
        "success_rate": len(succ) / n,
        "collision_rate": sum(1 for e in episodes if e.collided) / n,
        "avg_path_length": _mean([e.path_length for e in succ]),
        "avg_duration": _mean([e.duration for e in succ]),
        "spl": spl,
        "smoothness": _mean(jerks),
        "avg_min_clearance": _mean([e.min_clearance for e in episodes]),
    }


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0
