"""Evaluation metrics: pure Python, unit-testable locally.

Metric definitions (matching original specification item h):
 - success_rate       arrival rate
 - collision_rate     collision rate
 - avg_path_length    mean path length of successful trials (m)
 - avg_duration       mean successful-trial duration (s)
 - spl                Success weighted by Path Length, standard navigation metric
 - smoothness         mean |delta omega| for successful trials (lower is smoother)
 - avg_min_clearance  mean minimum scan distance across trials (m, safety margin)
"""

from dataclasses import dataclass, field


@dataclass
class EpisodeResult:
    success: bool
    collided: bool
    path_length: float          # Total trajectory length (m)
    duration: float             # Duration (s)
    shortest_path: float        # Straight-line start-goal distance (SPL denominator)
    min_clearance: float        # Minimum scan distance in this trial (m)
    angular_jerks: list = field(default_factory=list)  # Per-step |delta omega|


def aggregate(episodes) -> dict:
    n = len(episodes)
    if n == 0:
        raise ValueError("No episodes to aggregate")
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
