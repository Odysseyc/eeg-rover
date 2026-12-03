"""EEG replay: every `period` seconds, turn the user's current intention into a real decoded label.

Subscribes /bci/intended (String: forward / reverse / left / right / none).
Publishes  /eeg/intent   (String: forward / reverse / left / right), the same thing the EEG team's
classifier will publish, so the real classifier can replace this node later.

Decoded labels come from a real subject's held-out BCI Competition IV 2a trials
(eeg/results/replay/subject_<N>.npz). With no intention ('none'), no decision is sent.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from mujoco_car_sim.bci_replay import ReplayBank, bank_path


class EEGReplay(Node):
    def __init__(self):
        super().__init__('eeg_replay')
        for k, v in {'subject': 1, 'bank_dir': '~/eeg-rover/eeg/results/replay',
                     'period': 2.0, 'seed': 0}.items():
            self.declare_parameter(k, v)
        p = lambda n: self.get_parameter(n).value
        path = bank_path(p('bank_dir'), int(p('subject')))
        self.bank = ReplayBank(path, seed=int(p('seed')))
        self.rng = np.random.default_rng(int(p('seed')))
        self.intended = 'none'
        self.n = self.n_correct = 0
        self.create_subscription(String, 'bci/intended', self.on_intended, 10)
        self.pub = self.create_publisher(String, 'eeg/intent', 10)
        self.create_timer(float(p('period')), self.decide)
        self.get_logger().info(f'Replaying subject {p("subject")} ({path}): decoder accuracy '
                               f'{self.bank.replay_accuracy:.0%}, one decision every {p("period")} s')

    def on_intended(self, msg):
        self.intended = msg.data

    def decide(self):
        if self.intended not in ('forward', 'reverse', 'left', 'right'):
            return
        decoded = self.bank.decode(self.intended, self.rng)
        self.n += 1
        self.n_correct += decoded == self.intended
        self.pub.publish(String(data=decoded))
        mark = 'ok' if decoded == self.intended else 'MISREAD'
        self.get_logger().info(f'intended {self.intended:7s} -> decoded {decoded:7s} {mark:7s} '
                               f'(session accuracy {self.n_correct / self.n:.0%})')


def main():
    rclpy.init()
    node = EEGReplay()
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
