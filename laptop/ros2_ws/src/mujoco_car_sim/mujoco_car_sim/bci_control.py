"""Turning decoded EEG commands into motion.

DirectControl   each decoded label is executed as-is until the next decision
SharedAutonomy  1) intent filter: a Bayesian belief over the user's intended command, updated with
                   the decoder's confusion matrix; the car only switches action once it is confident
                2) safety filter: lidar-based slowing, stopping and steering away from obstacles

Commands (agreed with the EEG team): left, right, forward, reverse.
A car can't turn in place, so 'left' / 'right' mean "drive forward while steering left / right".

Both return (speed m/s, yaw rate rad/s), i.e. a /cmd_vel. No ROS imports.
"""
import math
from dataclasses import dataclass

import numpy as np

from mujoco_car_sim.bci_replay import COMMANDS


@dataclass
class DriveParams:
    speed: float = 0.4          # m/s for forward
    turn_speed: float = 0.3     # m/s while turning
    reverse_speed: float = 0.25  # m/s backwards
    max_steer: float = 0.45     # rad front-wheel angle for left / right
    wheelbase: float = 0.32     # m (sim car); use 0.33 for the real rover


def command_to_twist(cmd, p):
    """Map a command to (v, w). 'stop' or None -> standstill."""
    if cmd == 'forward':
        v, delta = p.speed, 0.0
    elif cmd == 'reverse':
        v, delta = -p.reverse_speed, 0.0
    elif cmd == 'left':
        v, delta = p.turn_speed, p.max_steer
    elif cmd == 'right':
        v, delta = p.turn_speed, -p.max_steer
    else:
        return 0.0, 0.0
    return v, v * math.tan(delta) / p.wheelbase


def sector_min(angles, ranges, center, half_width):
    """Closest lidar return within +-half_width of `center` (radians, 0 = straight ahead)."""
    if ranges is None or len(ranges) == 0:
        return math.inf
    diff = np.abs((angles - center + math.pi) % (2 * math.pi) - math.pi)
    sel = ranges[diff <= half_width]
    sel = sel[np.isfinite(sel)]
    return float(sel.min()) if sel.size else math.inf


def side_room(angles, ranges, center, half_width, cap):
    """Average free distance (capped) within a sector: a robust 'how much room is on this side'."""
    if ranges is None or len(ranges) == 0:
        return cap
    diff = np.abs((angles - center + math.pi) % (2 * math.pi) - math.pi)
    sel = np.minimum(ranges[diff <= half_width], cap)
    return float(sel.mean()) if sel.size else cap


class DirectControl:
    name = 'direct'

    def __init__(self, params=None):
        self.p = params or DriveParams()
        self.action = None

    def on_decision(self, decoded):
        self.action = decoded

    def twist(self, angles=None, ranges=None, dt=0.05):
        return command_to_twist(self.action, self.p)


@dataclass
class SafetyParams:
    stop_dist: float = 0.35     # m: no motion toward an obstacle closer than this (front / rear sector)
    slow_dist: float = 1.0      # m: start slowing and steering away inside this distance
    half_width: float = math.radians(30)
    min_scale: float = 0.35     # never slow below this fraction while still allowed to move
    steer_gain: float = 1.0     # fraction of max_steer added at the closest allowed distance
    backoff_after: float = 1.0  # s blocked before backing off automatically
    backoff_time: float = 1.2   # s of reversing per back-off


class SharedAutonomy:
    name = 'shared'

    def __init__(self, confusion, params=None, safety=True, intent_filter=True,
                 threshold=0.3, hazard=0.5, safety_params=None):
        # threshold / hazard were chosen on separate tuning courses (experiment seeds 100-107), not on
        # the reported test courses. Stricter filtering (e.g. 0.6 / 0.15) added so much lag at one
        # decision per 2 s that it lowered success; see experiments/README.md.
        self.p = params or DriveParams()
        self.sp = safety_params or SafetyParams()
        self.C = np.eye(4) * 0.96 + 0.01 if confusion is None else np.asarray(confusion, dtype=float)  # rows intended, cols decoded
        self.safety, self.intent_filter = safety, intent_filter
        self.threshold, self.hazard = threshold, hazard
        self.belief = np.full(4, 0.25)
        self.action = None
        self.blocked_for = 0.0
        self.backoff_left = 0.0

    @property
    def confidence(self):
        return float(self.belief.max())

    def on_decision(self, decoded):
        if not self.intent_filter:
            self.action = decoded
            return
        # The user may change their mind between decisions (hazard), then Bayes' rule with the
        # decoder's confusion matrix: P(intended | decoded) ~ P(decoded | intended) * prior.
        b = (1 - self.hazard) * self.belief + self.hazard / 4
        b = b * self.C[:, COMMANDS.index(decoded)]
        self.belief = b / b.sum()
        if self.belief.max() >= self.threshold:
            self.action = COMMANDS[int(self.belief.argmax())]

    def twist(self, angles=None, ranges=None, dt=0.05):
        """Command for this control tick. `dt` = time since the previous call (for the back-off timer)."""
        v, w = command_to_twist(self.action, self.p)
        if not self.safety or ranges is None:
            return v, w
        sp = self.sp
        rear = sector_min(angles, ranges, math.pi, sp.half_width)

        # Autonomous back-off: if the car has been blocked for a while, reverse briefly by itself
        # instead of waiting for the user to produce a (slow, error-prone) 'reverse' command.
        if self.backoff_left > 0:
            self.backoff_left -= dt
            return (-0.8 * self.p.reverse_speed, 0.0) if rear > sp.stop_dist else (0.0, 0.0)
        if v == 0.0:
            self.blocked_for = 0.0
            return v, w

        delta = math.atan(self.p.wheelbase * w / v)
        if v > 0:
            # Look where the car is heading: straight ahead, or toward the side it is steering to.
            heading = (delta / self.p.max_steer) * math.radians(35)
            d = sector_min(angles, ranges, heading, sp.half_width)
            cap = 2 * sp.slow_dist
            left = side_room(angles, ranges, math.radians(45), math.radians(35), cap)
            right = side_room(angles, ranges, math.radians(-45), math.radians(35), cap)
        else:
            d = rear
            left = right = 0.0
        if d < sp.stop_dist:
            self.blocked_for += dt
            if v > 0 and self.blocked_for > sp.backoff_after and rear > sp.stop_dist:
                self.backoff_left, self.blocked_for = sp.backoff_time, 0.0
            return 0.0, 0.0
        self.blocked_for = 0.0
        if d < sp.slow_dist:
            closeness = (sp.slow_dist - d) / (sp.slow_dist - sp.stop_dist)  # 0 far .. 1 at stop_dist
            v *= max(sp.min_scale, 1.0 - closeness)
            if v > 0:  # steer toward the side with more room
                away = 1.0 if left > right else -1.0
                delta = float(np.clip(delta + away * sp.steer_gain * closeness * self.p.max_steer,
                                      -self.p.max_steer, self.p.max_steer))
        return v, v * math.tan(delta) / self.p.wheelbase


def make_controller(mode, confusion=None, params=None):
    """mode: direct | shared | intent_only | safety_only"""
    if mode == 'direct':
        return DirectControl(params)
    if mode == 'shared':
        return SharedAutonomy(confusion, params)
    if mode == 'intent_only':
        c = SharedAutonomy(confusion, params, safety=False)
        c.name = 'intent_only'
        return c
    if mode == 'safety_only':
        c = SharedAutonomy(confusion, params, intent_filter=False)
        c.name = 'safety_only'
        return c
    raise ValueError(f'unknown mode {mode}')
