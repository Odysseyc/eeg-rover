"""Keyboard stand-in for the user's *intention* (not a driving command).

Hold an arrow key to intend a command: Up = forward, Down = reverse, Left = left, Right = right.
Hold Space for an emergency stop (bypasses the EEG decoder entirely).
Publishes /bci/intended (std_msgs/String) at 10 Hz: one of forward, reverse, left, right, none,
and /bci/estop (std_msgs/Bool) at 10 Hz: true while Space is held.
eeg_replay turns the intention into a realistically decoded EEG label every few seconds.
Like keyboard_teleop, it only listens while the MuJoCo window is focused (click it first).
"""
import threading

import rclpy
from pynput import keyboard
from rclpy.node import Node
from std_msgs.msg import Bool, String

from mujoco_car_sim.keyboard_teleop import FocusChecker, xdisplay

KEYS = {keyboard.Key.up: 'forward', keyboard.Key.down: 'reverse',
        keyboard.Key.left: 'left', keyboard.Key.right: 'right'}


class IntentKeyboard(Node):
    def __init__(self):
        super().__init__('intent_keyboard')
        self.declare_parameter('require_viewer_focus', True)
        self.declare_parameter('window_title', 'MuJoCo')
        self.focus = (FocusChecker(self.get_parameter('window_title').value, self.get_logger())
                      if self.get_parameter('require_viewer_focus').value and xdisplay else None)
        self.held, self.lock = [], threading.Lock()  # most recent key last
        self.space = False
        self.pub = self.create_publisher(String, 'bci/intended', 10)
        self.estop_pub = self.create_publisher(Bool, 'bci/estop', 10)
        self.listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        self.listener.start()
        self.create_timer(0.1, self.tick)
        self.get_logger().info('Click the MuJoCo window, then HOLD an arrow key for what you intend. '
                               'Hold Space to stop.')

    def on_press(self, key):
        if key == keyboard.Key.space:
            self.space = True
        if key in KEYS:
            with self.lock:
                if KEYS[key] in self.held:
                    self.held.remove(KEYS[key])
                self.held.append(KEYS[key])

    def on_release(self, key):
        if key == keyboard.Key.space:
            self.space = False
        if key in KEYS:
            with self.lock:
                if KEYS[key] in self.held:
                    self.held.remove(KEYS[key])

    def tick(self):
        with self.lock:
            intent = self.held[-1] if self.held else 'none'
        if self.focus is not None and not self.focus.focused():
            intent = 'none'
        self.pub.publish(String(data=intent))
        self.estop_pub.publish(Bool(data=self.space))  # Space works even without window focus

    def destroy_node(self):
        self.listener.stop()
        super().destroy_node()


def main():
    rclpy.init()
    node = IntentKeyboard()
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
