"""Pure sensor-validity checks shared by runtime and regression tests."""
import math

import numpy as np


SOURCE_TOLERANCE_S = 0.5
RECEIVE_TOLERANCE_S = 2.0
FAULT_GRACE_S = 5.0


def resample_scan(message):
    """Return a complete 360-beam scan; all +inf remains a valid no-echo scan."""
    if message.header.frame_id != 'lidar_link' or message.angle_increment <= 0:
        raise ValueError('scan_contract')
    angles = -math.pi + np.arange(360) * 2 * math.pi / 360
    indices = np.rint((angles-message.angle_min)/message.angle_increment).astype(int)
    if len(message.ranges) == 0 or not np.all((indices >= 0) & (indices < len(message.ranges))):
        raise ValueError('scan_empty_or_incomplete')
    data = np.asarray(message.ranges, dtype=np.float32)[indices]
    if np.isnan(data).any() or np.isneginf(data).any():
        raise ValueError('scan_nonfinite')
    return data


def input_fault(now, wall, *, clock_wall, odom_wall, scan_wall,
                odom_stamp, scan_stamp, invalid_inputs=()):
    """Classify source-time failures separately from message reception."""
    if invalid_inputs:
        return ','.join(sorted(invalid_inputs))
    if wall-clock_wall > RECEIVE_TOLERANCE_S:
        return 'clock_receive_stale'
    if wall-scan_wall > RECEIVE_TOLERANCE_S:
        return 'scan_receive_stale'
    if wall-odom_wall > RECEIVE_TOLERANCE_S:
        return 'odom_receive_stale'
    if abs(now-scan_stamp) > SOURCE_TOLERANCE_S:
        return 'scan_source_stale'
    if abs(now-odom_stamp) > SOURCE_TOLERANCE_S:
        return 'odom_source_stale'
    return None
