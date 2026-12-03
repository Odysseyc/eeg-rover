"""EEG replay: turn an intended command into a realistically decoded one.

Uses the held-out (day 2) trials saved by eeg/train_baseline.py. Each subject's trials are split,
per class, into two halves:
  * calibration half -> the confusion matrix P(decoded | intended) the shared-autonomy layer may use
  * replay half      -> the pool real decoded labels are drawn from while driving
so the controller never "sees" the exact trials that are replayed to it.

No ROS imports: used by both the ROS nodes and the offline experiment.
"""
from pathlib import Path

import numpy as np

COMMANDS = ['left', 'right', 'forward', 'reverse']
CLASS_TO_COMMAND = {'left_hand': 'left', 'right_hand': 'right', 'feet': 'forward', 'tongue': 'reverse'}


class ReplayBank:
    def __init__(self, path, calib_fraction=0.5, seed=0):
        d = np.load(path)
        y_true = np.array([CLASS_TO_COMMAND[str(c)] for c in d['y_true']])
        y_pred = np.array([CLASS_TO_COMMAND[str(c)] for c in d['y_pred']])
        rng = np.random.default_rng(seed)
        self.subject = Path(path).stem.replace('subject_', '')
        self.pool = {}
        counts = np.ones((4, 4))  # add-one smoothing so no decoded label is ever "impossible"
        for i, c in enumerate(COMMANDS):
            idx = rng.permutation(np.flatnonzero(y_true == c))
            n_cal = int(round(len(idx) * calib_fraction))
            cal, rep = idx[:n_cal], idx[n_cal:]
            for j, c2 in enumerate(COMMANDS):
                counts[i, j] += np.sum(y_pred[cal] == c2)
            self.pool[c] = y_pred[rep] if len(rep) else y_pred[idx]
        self.confusion = counts / counts.sum(axis=1, keepdims=True)  # rows: intended, cols: decoded
        self.replay_accuracy = float(np.mean([np.mean(self.pool[c] == c) for c in COMMANDS]))

    @classmethod
    def perfect(cls):
        """A flawless decoder, for reference runs."""
        bank = cls.__new__(cls)
        bank.subject = 'perfect'
        bank.pool = {c: np.array([c]) for c in COMMANDS}
        bank.confusion = np.full((4, 4), 0.01) + np.eye(4) * 0.96
        bank.replay_accuracy = 1.0
        return bank

    def decode(self, intended, rng):
        """One classifier decision for a user who intends `intended`."""
        return str(rng.choice(self.pool[intended]))


def bank_path(bank_dir, subject):
    return Path(bank_dir).expanduser() / f'subject_{subject}.npz'
