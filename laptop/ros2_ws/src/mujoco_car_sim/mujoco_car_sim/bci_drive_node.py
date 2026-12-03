"""Drive from decoded EEG labels: direct control or shared autonomy.

Subscribes /eeg/intent (String: forward / reverse / left / right) and, if available, /scan (lidar).
Publishes  /cmd_vel at 20 Hz (to the simulator, or to the real rover through rover_bridge).

  mode:=direct       each decoded label is executed as-is until the next one
  mode:=shared       intent filter + lidar safety filter (slows, steers away, stops, backs off)
  mode:=intent_only / safety_only   the two halves on their own (for comparisons)

Without /scan (the real rover has no lidar yet) the safety filter can't act, so shared autonomy
falls back to the intent filter only; a warning is printed.
The car stops if no decision arrives for `decision_timeout` seconds, and immediately while
/bci/estop (std_msgs/Bool, Space in intent_keyboard) is true.
"""
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String

from mujoco_car_sim.bci_control import COMMANDS, DriveParams, make_controller
from mujoco_car_sim.bci_replay import ReplayBank, bank_path


class BCIDrive(Node):
    def __init__(self):
        super().__init__('bci_drive')
        params = {'mode': 'shared', 'subject': 1, 'bank_dir': '~/eeg-rover/eeg/results/replay',
                  'use_scan': True, 'wheelbase': 0.32, 'speed': 0.4, 'turn_speed': 0.3,
                  'reverse_speed': 0.25, 'max_steer': 0.45, 'decision_timeout': 5.0}
        for k, v in params.items():
            self.declare_parameter(k, v)
        p = lambda n: self.get_parameter(n).value
        mode = p('mode')
        confusion = None
        if mode in ('shared', 'intent_only'):
            # Same calibration half the replay node uses (same default seed), never the replayed trials.
            confusion = ReplayBank(bank_path(p('bank_dir'), int(p('subject')))).confusion
        dp = DriveParams(speed=p('speed'), turn_speed=p('turn_speed'), reverse_speed=p('reverse_speed'),
                         max_steer=p('max_steer'), wheelbase=p('wheelbase'))
        self.ctrl = make_controller(mode, confusion, dp)
        self.timeout = float(p('decision_timeout'))
        self.last_decision = 0.0
        self.angles = self.ranges = None
        self.last_scan = 0.0
        self.use_scan = bool(p('use_scan'))
        if self.use_scan:
            self.create_subscription(LaserScan, 'scan', self.on_scan, 10)
        elif mode in ('shared', 'safety_only'):
            self.get_logger().warn('use_scan is false: the safety filter is OFF (no obstacle avoidance).')
        self.create_subscription(String, 'eeg/intent', self.on_intent, 10)
        self.estop_until = 0.0
        self.create_subscription(Bool, 'bci/estop', self.on_estop, 10)
        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.dt = 0.05
        self.create_timer(self.dt, self.tick)
        self.warned = False
        self.get_logger().info(f'BCI drive: mode={mode}')

    def on_scan(self, msg):
        n = len(msg.ranges)
        self.angles = msg.angle_min + np.arange(n) * msg.angle_increment
        r = np.asarray(msg.ranges, dtype=float)
        r[~np.isfinite(r) | (r <= msg.range_min)] = np.inf
        self.ranges = r
        self.last_scan = time.monotonic()

    def on_intent(self, msg):
        if msg.data in COMMANDS:
            self.ctrl.on_decision(msg.data)
            self.last_decision = time.monotonic()
            conf = getattr(self.ctrl, 'confidence', None)
            extra = f', confidence {conf:.2f}' if conf is not None else ''
            self.get_logger().info(f'decoded {msg.data:7s} -> action {self.ctrl.action}{extra}')

    def on_estop(self, msg):
        if msg.data:
            if time.monotonic() > self.estop_until:
                self.get_logger().warn('E-STOP')
            self.estop_until = time.monotonic() + 0.3

    def tick(self):
        now = time.monotonic()
        scan_ok = self.ranges is not None and now - self.last_scan < 1.0
        if self.use_scan and not scan_ok and not self.warned:
            self.get_logger().warn('No recent /scan: driving without the safety filter until it arrives.')
            self.warned = True
        if now < self.estop_until:
            v, w = 0.0, 0.0  # emergency stop from the keyboard (Space)
        elif now - self.last_decision > self.timeout:
            v, w = 0.0, 0.0  # no decisions for a while (user idle or decoder stopped): stand still
        else:
            v, w = self.ctrl.twist(self.angles if scan_ok else None, self.ranges if scan_ok else None, self.dt)
        msg = Twist()
        msg.linear.x, msg.angular.z = float(v), float(w)
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = BCIDrive()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
