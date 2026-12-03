"""Simulated EEG driving experiment: does shared autonomy help a noisy BCI?

Each trial: the car starts at the origin facing +x; a goal sits ~4.5 m ahead behind a random field of
box obstacles. A scripted user looks at the scene every `period` seconds and intends one command
(left / right / forward / reverse). That intention is replayed through a real subject's held-out
classifier output (eeg/results/replay), and the decoded label drives the car through one of:

  perfect      flawless decoder + direct control (reference)
  direct       decoded label executed as-is
  intent_only  Bayesian intent filter, no obstacle safety
  safety_only  decoded label executed as-is, plus the lidar safety filter
  shared       intent filter + safety filter (full shared autonomy)

All conditions see the same courses, the same user, and the same random decoder draws (per seed).
Metrics: success (reach goal within the time limit), collisions (contact onsets), time to goal.

Usage (from the repo root, in the eeg venv or any Python with mujoco + numpy + matplotlib):
  python experiments/bci_sim_experiment.py                      # all subjects, all modes, 20 seeds
  python experiments/bci_sim_experiment.py --subjects 5 --seeds 5
  python experiments/bci_sim_experiment.py --plot-only          # redo figures from saved trials
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / 'laptop' / 'ros2_ws' / 'src' / 'mujoco_car_sim'
sys.path.insert(0, str(PKG))

import mujoco  # noqa: E402

from mujoco_car_sim.bci_control import DriveParams, make_controller, sector_min, side_room  # noqa: E402
from mujoco_car_sim.bci_replay import ReplayBank, bank_path  # noqa: E402
from mujoco_car_sim.vehicle import WHEELS, AckermannKinematics, Geometry, WheelPID  # noqa: E402

MODEL = PKG / 'models' / 'ackermann_car.xml'
MODES = ['perfect', 'direct', 'intent_only', 'safety_only', 'shared']
FIELDS = ['subject', 'mode', 'seed', 'success', 'time', 'collisions', 'path_length',
          'decisions', 'decoded_correct', 'end_reason']


# ------------------------------------------------------------------ course

def build_course(seed):
    rng = np.random.default_rng(10_000 + seed)
    spec = mujoco.MjSpec.from_file(str(MODEL))
    goal = np.array([4.5, rng.uniform(-1.5, 1.5)])
    boxes = []
    target = int(rng.integers(8, 13))
    for _ in range(500):
        if len(boxes) >= target:
            break
        x, y = rng.uniform(1.2, 3.8), rng.uniform(-2.2, 2.2)
        hx, hy = rng.uniform(0.08, 0.22, 2)
        r = math.hypot(hx, hy)
        if math.hypot(x, y) < 1.0 + r or math.hypot(x - goal[0], y - goal[1]) < 0.8 + r:
            continue
        boxes.append((x, y, rng.uniform(0, math.pi), hx, hy))
    for i, (x, y, yaw, hx, hy) in enumerate(boxes):
        g = spec.worldbody.add_geom()
        g.name = f'obs_{i}'
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [hx, hy, 0.15]
        g.pos = [x, y, 0.15]
        g.quat = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        g.rgba = [0.85, 0.45, 0.2, 1]
    model = spec.compile()
    obs_ids = {model.geom(f'obs_{i}').id for i in range(len(boxes))}
    return model, goal, obs_ids, boxes


# ------------------------------------------------------------------ the scripted user

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def user_intent(pos, yaw, goal, angles, ranges):
    """What a sensible driver would ask for, looking at the scene (not at the decoder)."""
    front = sector_min(angles, ranges, 0.0, math.radians(30))
    if front < 0.5:
        return 'reverse'
    if front < 1.5:  # decisions only come every ~2 s, so start turning early
        left = side_room(angles, ranges, math.radians(45), math.radians(35), 2.0)
        right = side_room(angles, ranges, math.radians(-45), math.radians(35), 2.0)
        return 'left' if left > right else 'right'
    err = wrap(math.atan2(goal[1] - pos[1], goal[0] - pos[0]) - yaw)
    if abs(err) > 0.3:
        return 'left' if err > 0 else 'right'
    return 'forward'


# ------------------------------------------------------------------ one trial

def run_trial(course, bank, mode, seed, period=2.0, t_max=90.0, n_beams=72, record_path=False):
    model, goal, obs_ids, _ = course
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rng = np.random.default_rng(seed)  # same decoder draws for every mode (given the same intents)

    body = model.body('chassis').id
    m = model
    geom = Geometry(wheelbase=float(m.body('knuckle_fl').pos[0] - m.body('wheel_rl').pos[0]),
                    track=float(m.body('wheel_rl').pos[1] - m.body('wheel_rr').pos[1]),
                    wheel_radius=float(m.geom_size[m.body('wheel_rl').geomadr[0]][0]))
    kin = AckermannKinematics(geom)
    pid = WheelPID(0.15, 2.0, 0.0, 0.6)
    dofs = np.array([m.joint(f'wheel_{w}').dofadr[0] for w in WHEELS])
    drive = np.array([m.actuator(f'drive_{w}').id for w in WHEELS])
    steer = np.array([m.actuator('steer_fl').id, m.actuator('steer_fr').id])
    ctrl = make_controller('direct' if mode == 'perfect' else mode, bank.confusion,
                           DriveParams(wheelbase=geom.wheelbase))

    site = m.site('lidar').id
    angles = -math.pi + np.arange(n_beams) * (2 * math.pi / n_beams)
    dirs = np.stack([np.cos(angles), np.sin(angles), np.zeros(n_beams)], axis=1)
    geomid = np.zeros(n_beams, dtype=np.int32)
    dist = np.zeros(n_beams)

    def lidar():
        R = data.site_xmat[site].reshape(3, 3)
        mujoco.mj_multiRay(m, data, data.site_xpos[site].copy(), (dirs @ R.T).flatten(), None, 1, body,
                           geomid, dist, None, n_beams, 10.0)
        r = dist.copy()
        r[r < 0] = np.inf
        return r

    def pose():
        p = data.xpos[body][:2].copy()
        w, x, y, z = data.xquat[body]
        return p, math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    control_dt, sub = 0.05, 5           # 20 Hz control; wheel PID at 100 Hz
    sub_dt = control_dt / sub
    nstep = max(1, round(sub_dt / m.opt.timestep))
    t, next_decision = 0.0, period
    collisions, touching, decisions, correct, length = 0, False, 0, 0, 0.0
    last_pos, path, reason = pose()[0], [], 'timeout'
    ranges = lidar()
    while t < t_max:
        pos, yaw = pose()
        if t >= next_decision:
            intended = user_intent(pos, yaw, goal, angles, ranges)
            decoded = intended if mode == 'perfect' else bank.decode(intended, rng)
            ctrl.on_decision(decoded)
            decisions += 1
            correct += decoded == intended
            next_decision += period
        v, w = ctrl.twist(angles, ranges, control_dt)
        sl, sr, targets = kin(v, w)
        data.ctrl[steer] = (sl, sr)
        for _ in range(sub):
            data.ctrl[drive] = pid(targets, data.qvel[dofs], sub_dt)
            mujoco.mj_step(m, data, nstep)
        t += control_dt
        ranges = lidar()

        hit = False
        for c in data.contact[:data.ncon]:
            if (c.geom1 in obs_ids and m.geom_bodyid[c.geom2] != 0) or \
               (c.geom2 in obs_ids and m.geom_bodyid[c.geom1] != 0):
                hit = True
                break
        if hit and not touching:
            collisions += 1
        touching = hit

        pos, yaw = pose()
        length += float(np.linalg.norm(pos - last_pos))
        last_pos = pos
        if record_path and int(round(t / control_dt)) % 5 == 0:
            path.append(pos.tolist())
        if np.linalg.norm(pos - goal) < 0.5:
            reason = 'goal'
            break
        if np.max(np.abs(pos)) > 5.8:
            reason = 'out_of_bounds'
            break
        if data.xmat[body][8] < 0.5:  # chassis z-axis tilted past 60 degrees
            reason = 'flipped'
            break
    out = dict(success=int(reason == 'goal'), time=round(t, 2), collisions=collisions,
               path_length=round(length, 2), decisions=decisions,
               decoded_correct=round(correct / decisions, 3) if decisions else '', end_reason=reason)
    if record_path:
        out['path'] = path
    return out


# ------------------------------------------------------------------ plots

def plot_all(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    subjects = sorted({int(r['subject']) for r in rows if r['subject'] != 'perfect'})
    modes = [m for m in MODES if m != 'perfect' and any(r['mode'] == m for r in rows)]
    perfect = [r for r in rows if r['mode'] == 'perfect']

    def stat(subject, mode, key, fn=np.mean):
        vals = [float(r[key]) for r in rows if r['mode'] == mode and str(r['subject']) == str(subject)]
        return fn(vals) if vals else np.nan

    labels = {'direct': 'Direct', 'intent_only': 'Intent filter', 'safety_only': 'Safety filter',
              'shared': 'Shared autonomy'}
    for key, ylabel, fname, ylim in [('success', 'success rate', 'success_by_subject.png', (0, 1.05)),
                                     ('collisions', 'collisions per trial', 'collisions_by_subject.png', None)]:
        fig, ax = plt.subplots(figsize=(11, 4))
        x = np.arange(len(subjects) + 1)
        w = 0.8 / len(modes)
        for k, mode in enumerate(modes):
            vals = [stat(s, mode, key) for s in subjects]
            vals.append(np.nanmean(vals))
            ax.bar(x + (k - (len(modes) - 1) / 2) * w, vals, w, label=labels[mode])
        if perfect:
            ax.axhline(np.mean([float(r[key]) for r in perfect]), color='k', ls='--', lw=1,
                       label='Perfect decoder')
        ax.set_xticks(x, [f'S{s}' for s in subjects] + ['Mean'])
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend(fontsize=8, ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.12), frameon=False)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)

    # success vs decoder accuracy (one point per subject per mode)
    acc = json.loads((out / 'decoder_accuracy.json').read_text()) if (out / 'decoder_accuracy.json').exists() else {}
    if acc:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for mode in modes:
            xs = [acc[str(s)] for s in subjects]
            ys = [stat(s, mode, 'success') for s in subjects]
            ax.plot(xs, ys, 'o', label=labels[mode])
        ax.set_xlabel('decoder accuracy (replayed trials)')
        ax.set_ylabel('success rate')
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / 'success_vs_accuracy.png', dpi=150)
        plt.close(fig)


def plot_example(out, subject, seed, period):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    course = build_course(seed)
    bank = ReplayBank(bank_path(REPO / 'eeg' / 'results' / 'replay', subject))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, mode in zip(axes, ['direct', 'shared']):
        r = run_trial(course, bank, mode, seed, period=period, record_path=True)
        for (x, y, yaw, hx, hy) in course[3]:
            rect = patches.Rectangle((-hx, -hy), 2 * hx, 2 * hy, color='0.45')
            rect.set_transform(matplotlib.transforms.Affine2D().rotate(yaw).translate(x, y) + ax.transData)
            ax.add_patch(rect)
        p = np.array(r['path']) if r['path'] else np.zeros((1, 2))
        ax.plot(p[:, 0], p[:, 1], 'k-', lw=1.5)
        ax.plot(0, 0, 'ks', ms=7)
        ax.add_patch(plt.Circle(course[1], 0.5, fill=False, ls='--', color='k'))
        ax.set_title(f'{"Direct" if mode == "direct" else "Shared autonomy"}: '
                     f'{"reached goal" if r["success"] else r["end_reason"].replace("_", " ")}, '
                     f'{r["collisions"]} collision{"s" if r["collisions"] != 1 else ""}', fontsize=10)
        ax.set_aspect('equal')
        ax.set_xlim(-1, 5.5)
        ax.set_ylim(-3, 3)
        ax.set_xlabel('x (m)')
    axes[0].set_ylabel('y (m)')
    fig.suptitle(f'Subject {subject}, same course and same user', fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f'example_paths_S{subject}.png', dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--subjects', type=int, nargs='+', default=list(range(1, 10)))
    ap.add_argument('--modes', nargs='+', default=MODES, choices=MODES)
    ap.add_argument('--seeds', type=int, default=20)
    ap.add_argument('--period', type=float, default=2.0, help='seconds between EEG decisions')
    ap.add_argument('--out', default=str(REPO / 'experiments' / 'results'))
    ap.add_argument('--plot-only', action='store_true')
    ap.add_argument('--example', type=int, nargs=2, metavar=('SUBJECT', 'SEED'),
                    help='also draw direct vs shared paths for one subject and seed')
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trials = out / 'trials.csv'
    rows = list(csv.DictReader(trials.open())) if trials.exists() else []

    if not args.plot_only:
        done = {(r['subject'], r['mode'], r['seed']) for r in rows}
        acc_path = out / 'decoder_accuracy.json'
        acc = json.loads(acc_path.read_text()) if acc_path.exists() else {}
        new = trials.exists()
        with trials.open('a', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=FIELDS)
            if not new:
                wr.writeheader()
            for seed in range(args.seeds):
                course = build_course(seed)
                if 'perfect' in args.modes and ('perfect', 'perfect', str(seed)) not in done:
                    r = run_trial(course, ReplayBank.perfect(), 'perfect', seed, args.period)
                    r.update(subject='perfect', mode='perfect', seed=seed)
                    wr.writerow({k: r[k] for k in FIELDS})
                    rows.append({k: str(r[k]) for k in FIELDS})
                for s in args.subjects:
                    bank = ReplayBank(bank_path(REPO / 'eeg' / 'results' / 'replay', s))
                    acc[str(s)] = bank.replay_accuracy
                    for mode in args.modes:
                        if mode == 'perfect' or (str(s), mode, str(seed)) in done:
                            continue
                        t0 = time.time()
                        r = run_trial(course, bank, mode, seed, args.period)
                        r.update(subject=s, mode=mode, seed=seed)
                        wr.writerow({k: r[k] for k in FIELDS})
                        f.flush()
                        rows.append({k: str(r[k]) for k in FIELDS})
                        print(f'seed {seed:2d} S{s} {mode:11s} {"GOAL" if r["success"] else r["end_reason"]:13s} '
                              f't={r["time"]:5.1f}s coll={r["collisions"]} ({time.time() - t0:.1f}s)', flush=True)
        acc_path.write_text(json.dumps(acc, indent=2))

    # summary table
    subjects = sorted({r['subject'] for r in rows}, key=lambda s: (s == 'perfect', s))
    lines = ['subject,mode,trials,success_rate,collisions_per_trial,median_time_success']
    for s in subjects:
        for mode in MODES:
            rs = [r for r in rows if r['subject'] == s and r['mode'] == mode]
            if not rs:
                continue
            succ = [float(r['time']) for r in rs if r['success'] == '1']
            lines.append(f'{s},{mode},{len(rs)},{np.mean([int(r["success"]) for r in rs]):.3f},'
                         f'{np.mean([int(r["collisions"]) for r in rs]):.2f},'
                         f'{np.median(succ) if succ else float("nan"):.1f}')
    for mode in MODES:
        rs = [r for r in rows if r['mode'] == mode and r['subject'] != 'perfect']
        if rs:
            succ = [float(r['time']) for r in rs if r['success'] == '1']
            lines.append(f'all,{mode},{len(rs)},{np.mean([int(r["success"]) for r in rs]):.3f},'
                         f'{np.mean([int(r["collisions"]) for r in rs]):.2f},'
                         f'{np.median(succ) if succ else float("nan"):.1f}')
    (out / 'summary.csv').write_text('\n'.join(lines) + '\n')
    print('\n'.join(l for l in lines if l.startswith('all') or l.startswith('perfect')))
    plot_all(rows, out)
    if args.example:
        plot_example(out, args.example[0], args.example[1], args.period)
    print(f'Results in {out}')


if __name__ == '__main__':
    main()
