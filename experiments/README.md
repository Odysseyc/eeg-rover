# Simulated EEG driving: direct control vs. shared autonomy

`bci_sim_experiment.py` drives the MuJoCo car through obstacle courses using **real decoded EEG labels**
(held-out BCI Competition IV 2a trials from `eeg/results/replay`), and compares how the labels are turned into motion.

## Setup
- **Courses:** 20 test courses (seeds 0-19). The car starts at the origin; the goal (0.5 m radius) is 4.5 m ahead,
  behind 8-12 random box obstacles. 90 s time limit; leaving the 11.6 m arena counts as a failure.
- **User:** a scripted driver that looks at the scene every 2 s and intends one command
  (forward / reverse / left / right): head for the goal, turn toward open space when something is within 1.5 m,
  reverse when something is within 0.5 m. Same user in every condition.
- **Decoder:** each intention is replaced by the decoded label of a random held-out trial of that class for the subject.
  Each subject's trials are split in half: one half gives the confusion matrix the intent filter uses, the other half is
  what gets replayed, so the controller never sees the trials it is tested on.
- **Conditions:** `perfect` (flawless decoder, reference), `direct` (labels executed as-is), `intent_only`
  (Bayesian intent filter), `safety_only` (lidar safety filter), `shared` (both).
  The safety filter slows down and steers toward open space near obstacles, stops before contact, and backs off by
  itself after being blocked for 1 s.
- **Tuning:** the intent filter's threshold (0.3) and hazard rate (0.5) were picked on separate tuning courses
  (seeds 100-107), not on the test courses.

Run: `python experiments/bci_sim_experiment.py` (about 8 minutes on one CPU core; `--plot-only` redraws figures).

## Results (9 subjects x 20 courses per condition)

| Condition | Success | Collisions / trial | Success with zero collisions |
|---|---|---|---|
| Perfect decoder (reference) | 100% | 2.3 | 70% |
| Direct | 65% | 5.8 | 30% |
| Intent filter only | 68% | 7.7 | 29% |
| Safety filter only | 70% | 0.03 | 69% |
| **Shared autonomy** | **69%** | **0.11** | **69%** |

| Subject | Decoder accuracy | Direct: success | Direct: collisions/trial | Shared: success | Shared: collisions/trial |
|---|---|---|---|---|---|
| S1 | 85% | 95% | 3.3 | 95% | 0.0 |
| S2 | 54% | 5% | 7.8 | 25% | 0.4 |
| S3 | 85% | 100% | 3.1 | 100% | 0.0 |
| S4 | 62% | 40% | 10.8 | 70% | 0.1 |
| S5 | 46% | 20% | 11.2 | 30% | 0.1 |
| S6 | 52% | 50% | 5.8 | 40% | 0.3 |
| S7 | 77% | 80% | 3.0 | 90% | 0.0 |
| S8 | 77% | 100% | 3.5 | 100% | 0.0 |
| S9 | 79% | 95% | 3.9 | 75% | 0.0 |

Figures: `results/success_by_subject.png`, `results/collisions_by_subject.png`, `results/success_vs_accuracy.png`,
`results/example_paths_S4.png` (same course and user: direct times out with 21 collisions, shared reaches the goal with 0).

## Takeaways
- Shared autonomy cut collisions from 5.8 to 0.1 per trial and raised collision-free success from 30% to 69%,
  essentially the 70% a perfect decoder gets in this setup (which still collides, since decisions only come every 2 s).
- Overall success barely changed (65% to 69%). The gain is safety, not getting there more often.
- The biggest improvements were for weaker decoders (S4: 40% to 70% success; S2: 5% to 25%), but not all of them:
  S6 and S9 succeeded less often with shared autonomy (more time spent slowed down or backing off near obstacles).
- Filtering intent on its own did not help: at one decision per 2 s, waiting for more evidence adds lag that costs
  more than the errors it removes. Stricter settings (threshold 0.6, hazard 0.15) were clearly worse on the tuning courses.

## Limitations
- Simulated user and simulated car; the user model is simple and identical across subjects.
- Decoded labels are resampled from about 36 held-out trials per class per subject, independently each decision.
  Real EEG errors may be correlated over time (fatigue, attention).
- The real rover has no lidar yet, so the safety filter can't run on it.
