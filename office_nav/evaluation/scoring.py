"""Terminal-state scoring independent of ROS, Isaac and training imports."""
import math


GOAL_TOLERANCE_M = 0.2
TRUTH_MAX_AGE_S = 1.0


def score_attempt(*, termination_reason, distance, contacts=(), unclassified=(),
                  contact_reporting, truth_age_s,
                  goal_tolerance=GOAL_TOLERANCE_M,
                  truth_max_age_s=TRUTH_MAX_AGE_S):
    """Return a score while preserving any non-success terminal reason."""
    finite_distance = math.isfinite(float(distance))
    truth_fresh = math.isfinite(float(truth_age_s)) and truth_age_s <= truth_max_age_s
    contact_ok = bool(contact_reporting) and truth_fresh
    reached = finite_distance and distance < goal_tolerance
    reason = str(termination_reason or 'unknown')
    success = False
    if reason == 'success':
        if not truth_fresh:
            reason = 'truth_stale'
        elif not contact_ok:
            reason = 'contact_monitor_unavailable'
        elif contacts:
            reason = 'collision'
        elif unclassified:
            reason = 'unclassified_contact'
        elif not finite_distance:
            reason = 'truth_invalid'
        elif not reached:
            reason = 'goal_not_reached'
        else:
            success = True
    return dict(success=success, reason=reason, reached_0_2=bool(reached),
                goal_tolerance_m=goal_tolerance, truth_age_s=truth_age_s,
                truth_max_age_s=truth_max_age_s, contact_ok=contact_ok)
