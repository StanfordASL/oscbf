---
venue: IROS
year: 2025
repo: StanfordASL__oscbf
url: https://github.com/StanfordASL/oscbf
commit: 6082329
paper: "Safe, Task-Consistent Manipulation with Operational Space Control Barrier Functions"
languages: Python (JAX)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (criterion.txt, requirements.txt, run_sim.py, evaluate.py, speed.py, check_relaxation.py, demo.sh)
base_image: python:3.10.18-slim-bookworm
gpu_required: "no"
data: none (simulation in the code)
demo: "The authors' examples run headless in PyBullet with scripted targets, own scoring of the barrier values, controls without the safety filter, and the timings of Table II and Fig. 4"
run_command: docker build -t oscbf . && docker run --rm --init --network none oscbf
result: partial
result_detail: "All five constraints together: worst violation 0.5 mm (without filter 0.55 m). Fig. 5: line deviation 33 mm with velocity control, 3.5 mm with torque control. Clutter, 50 bodies, 10 seeds: torque control at most 1.1 mm inside the obstacles, velocity control 2.9-15.9 mm in all 10 (paper: no collisions). Speed with 168 constraints 2.55/2.13 kHz (paper 3.24/2.94, faster CPU); torque with 420 constraints 0.82 kHz (paper over 1 kHz). Four of the eleven checks fail"
fixes: "numpy 1.26.4 (cbfpy 0.0.1 needs numpy<2); PyBullet GUI replaced by DIRECT mode, mouse target by scripted targets, and a stop after a fixed time, all from a wrapper"
image_size: 1.12 GB
build_minutes: 2
work_minutes: 102
date: "2026-12-28"
---

## Summary

OSCBF is a safety filter for robot arms: a small optimization changes the command as little as possible so that no constraint (workspace, joint limits, singularity, obstacles) is violated. We ran the authors' three simulation experiments and the timings on a CPU. With all constraints active the arm stays safe within 0.5 mm, and the advantage of torque control in fast motions (Fig. 5) is clear. In dense clutter, velocity control enters the obstacles by up to 16 mm. The claim of 1 kHz with 400 constraints was not reached on our first, slower computer, but it was on the second one. The result is **partial**: of the eleven checks fixed before the first run, four failed on the first computer and three on the second.

## Repository

- `oscbf/examples/`: `multiple_safety_conditions.py` (Sec. V-B, torque only), `cluttered_tabletop.py` (V-C), `dynamic_motion.py` (V-D). `test/test_speed.py` times two torque cases. MIT licence.
- The Franka model comes from `pybullet_robots`, according to its README; no separate licence for the meshes is included.
- The target is moved with the mouse, except in `dynamic_motion.py`. **The teleoperated trajectories of the paper are not in the repository.**
- **The constraints are soft**, as the paper describes in Eq. 6: `cbfpy` relaxes them by default (`relax_cbf=True`, penalty 1e3), and the examples keep the default. (The first version of this log said that the paper has no slack. That was wrong.)

## Steps

1. Criterion written before the first run (`docker/criterion.txt`). Tolerance: 1 mm, 1 mrad, 1e-4 in manipulability.
2. The first build failed: `cbfpy 0.0.1 depends on numpy<2`. Fixed with numpy 1.26.4. The cause was our own list of versions; `cbfpy` declares this limit itself, so the `pip install -e .` of the README chooses numpy 1.26.4 and works (tested later, on 2026-12-29).
3. `run_sim.py` calls the unmodified `main()` of each example. **Ours:** the targets of V-B and V-C, the single-constraint configurations, and the velocity version of `multiple_safety_conditions.py`, made from the authors' functions.
4. `evaluate.py` recomputes the barrier values from the logged joint states with its own kinematics and the authors' 21 spheres. It agrees with PyBullet's link frames within 0.0001 mm.
5. After the short first run we added printed information to the evaluator (value after entering the box, name of the touching link). Checks and limits did not change.
6. After the full run, a diagnosis of the failures, with repeats at 1 kHz. These do not count for the criterion.

## Result

| Check | Paper | Ours | |
|---|---|---|---|
| A1 five constraints together, lowest barrier value | never below 0 | torque -0.50 mm, velocity -0.13 mm | pass |
| A2 each constraint alone | never below 0 | 7 of 10 runs within tolerance; end effector -153 mm (torque) and -5.9 mm (velocity), collision -34 mm (velocity) | FAIL |
| A3 the same without filter | - | all violated | pass |
| B1 fast motion, lowest value | stays inside | -10.4 mm, only at the start (see below) | FAIL |
| B2 largest distance to the straight line | velocity worse (figure only) | velocity 33.0 mm, torque 3.5 mm | pass |
| B3 the same without filter | - | 173 and 306 mm outside | pass |
| C1 clutter, all runs within 1 mm | no collisions | see next table | FAIL |
| C2 the same without filter | - | 60 of 60 runs more than 1 cm inside | pass |
| D1 order of the frequencies in Table II | - | as in the paper | pass |
| D2 ratio of 168 to 6 constraints | 0.341 / 0.410 (velocity / torque) | 0.273 / 0.382 | pass |
| D3 frequency claims | see Fig. 4 | torque with 420 constraints 0.82 kHz; other three pass | FAIL |

- **B1:** the authors' script starts the arm 10.4 mm outside the box. It enters after 0.03 s and then never leaves (lowest value +0.44 mm). We did not foresee this in the criterion, so the check stays a FAIL, but it does not contradict the paper.
- **A2:** the violations appear where something outside the single constraint acts. The velocity runs are practically at a singularity (manipulability about 0.001 or less) when the violation starts. In the torque run a joint sits at its mechanical stop, which that configuration does not include; at 1 kHz this run is safe (-0.09 mm), the two velocity runs are not. With all constraints together none of this happens.

Cluttered table, 10 random scenes per case, authors' step of 1/240 s, lowest value over all scenes:

| Bodies (constraints) | Torque | Scenes beyond 1 mm | Velocity | Scenes beyond 1 mm |
|---|---|---|---|---|
| 0 (21) | +9.7 mm | 0 | +16.0 mm | 0 |
| 10 (231) | -0.99 mm | 0 | -5.3 mm | 1 |
| 20 (441) | -0.99 mm | 0 | -3.7 mm | 5 |
| 50 (1071) | -1.11 mm | 2 | -15.9 mm | 10 |

- A smaller time step does not help: at 1 kHz with 50 bodies, torque -1.1 mm and velocity -4.3 to -20.4 mm. The cause is examined in "Test of this branch".
- **The real shape of the arm is larger than the 21 spheres.** With PyBullet's collision meshes, the hand, the fingers or link 6 or 7 enter an obstacle by more than 1 mm in 59 of the 60 filtered runs with obstacles, up to 38 mm. The paper calls its sphere model simple and says a more detailed one can be used.

Mean frequency in kHz (5th percentile), median of three repetitions, without compilation. Intel i7-7700T, 2 CPUs, load average 2.3, against an i7-1360P in the paper:

| Constraints | Velocity paper | ours | Torque paper | ours |
|---|---|---|---|---|
| Singularity, 1 | 9.55 (5.15) | 8.17 (7.43) | 6.14 (3.89) | 4.51 (4.02) |
| End effector, 6 | 9.49 (6.19) | 9.36 (8.79) | 7.17 (4.12) | 5.58 (4.99) |
| Joint limits, 14 | 9.99 (6.15) | 10.51 (9.75) | 7.72 (4.45) | 5.72 (4.12) |
| Collision, 21 | 7.48 (4.40) | 6.41 (5.64) | 5.71 (3.06) | 4.31 (3.86) |
| Whole body, 126 | 4.94 (3.33) | 4.21 (3.76) | 3.89 (2.59) | 3.11 (2.81) |
| All, 168 | 3.24 (2.35) | 2.55 (2.31) | 2.94 (2.25) | 2.13 (1.94) |
| Clutter, 420 | - | 0.67 (0.49) | over 1 | 0.82 (0.69) |
| Clutter, 1071 | well over 0.1 | 0.26 (0.23) | - | 0.26 (0.19) |

The authors' own `test_speed.py` passes (5.63 and 3.12 kHz; it asks for 1 kHz). The torque value at 420 constraints is 18 % below 1 kHz, about the same gap as in the rest of the torque column (20 to 27 %), so the claim is plausible on the authors' computer.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/StanfordASL__oscbf.git
cd StanfordASL__oscbf
docker build -t oscbf .
docker run --rm --init --network none oscbf            # one run of every kind, 3 minutes
mkdir -m 777 out
docker run --rm --init --network none -v "$PWD/out:/out" oscbf all    # everything, about 65 minutes
```

Both end with `[demo] RESULT: FAIL`, because of the checks above.

## Limitations / notes

- The trajectories of V-B and V-C are ours and push harder than an operator might; the paper's ones may avoid the violations. The paper gives no numbers for V-B and V-D.
- The clutter trajectory passes through obstacles on purpose, so the tracking error there is not comparable with the paper.
- The mesh distances use PyBullet's convex hulls and every 20th state.
- The hardware experiments (Fig. 6) were not tested.

## Reviewer note (2026-12-28)

The logged joint states were scored again with separate code (standard Franka DH parameters instead of the URDF; link 7 agrees within 0.0001 mm). The clutter table, the worst values with all five constraints, the four violations in A2 and B1, and the 33.0 and 3.5 mm of Fig. 5 come out the same. The 0.55 m without filter is the torque run; the velocity run reaches 1.07 m. Singularity and joint-limit values, mesh distances and timings were not recomputed.

## Test of this branch

2026-12-29, second computer (Intel i7-11700KF, 2 CPUs for the container, other programs running, load average 2 to 24 on 16 threads). Commit 6082329 is still the head of `main`. Same criterion, no changes.

**Default demo**: same values as before, `[demo] RESULT: FAIL` because of B1 (1 minute 47 seconds). **`all`**: 46 minutes. The simulated values with the filter agree with the tables above, except the velocity runs with 50 bodies: -14.5 instead of -15.9 mm, again beyond 1 mm in 10 of 10 scenes. Without the filter, two torque runs differ: 0.52 instead of 0.55 m outside with all five constraints, and 282 instead of 306 mm in the fast motion. The clutter runs at 1 kHz were not repeated. A2, B1 and C1 fail, and D3 passes here.

Mean frequency in kHz (5th percentile), median of three repetitions, load average 9 to 19:

| Constraints | Velocity | Torque |
|---|---|---|
| Singularity, 1 | 11.71 (9.10) | 6.58 (5.57) |
| End effector, 6 | 13.75 (10.65) | 8.01 (6.61) |
| Joint limits, 14 | 15.42 (12.04) | 10.17 (8.28) |
| Collision, 21 | 9.35 (7.58) | 6.45 (5.38) |
| Whole body, 126 | 6.57 (5.62) | 4.79 (4.15) |
| All, 168 | 4.04 (3.56) | 3.33 (2.95) |
| Clutter, 420 | 1.29 (1.07) | 1.35 (1.13) |
| Clutter, 1071 | 0.43 (0.39) | 0.46 (0.39) |

**Why does velocity control enter the obstacles?** Extra test, chosen after the results and not part of the criterion: `docker/check_relaxation.py`, 50 bodies, the same 10 scenes and target, 1/240 s. Everything is set from outside the authors' files.

| Velocity control, 50 bodies | Lowest value | Scenes beyond 1 mm | Steps where the solver did not converge |
|---|---|---|---|
| As released (soft, penalty 1e3, at most 30 iterations) | -14.5 mm | 10 | 41 to 73 % |
| The same with qpax 0.0.9 | -13.1 mm | 10 | 41 to 78 % |
| Penalty 1e4 | -24.8 mm | 10 | 60 to 86 % |
| Penalty 1e5 | -34.1 mm | 7 | 82 to 100 % |
| Penalty 1e2 | -9.8 mm | 7 | 4 to 21 % |
| Penalty 1e3, at most 300 iterations | -9.7 mm | 6 | 0 |
| Hard constraints | -9.8 mm | 6 | 0 |
| As released, joints that always reach the commanded speed | -0.2 mm | 0 | 42 to 84 % |
| Hard constraints, joints that always reach the commanded speed | 0.0 mm | 0 | 0 |

- **The soft constraint is not the cause.** With enough iterations, soft and hard constraints give the same result. In four scenes we also solved the hard problem at every state: its largest multiplier is 25, far below the penalty of 1e3, so both problems have the same solution. The commands of the released setting satisfy the barrier conditions in nearly all steps.
- **The joints do not reach the commanded speed.** The simulated motors have the torque limits of the robot. If we replace them with ideal ones, no scene is beyond 1 mm. The paper describes this limit of velocity control for Fig. 5.
- **The solver often stops at its limit of 30 iterations.** The command is then up to 4.6 rad/s away from the accurate solution (median per scene 0.06 to 0.5 rad/s), and it jumps: it changes by more than 0.5 rad/s from one step to the next in 276 to 898 of 2400 steps, against 1 to 13 with the accurate solution at the same states. Such jumps are harder to follow. In the four scenes checked, 60 iterations were enough at all states.
- **Torque control** does not change: -1.1 mm and 2 scenes beyond 1 mm, both as released (4 to 47 % of the steps not converged) and with hard constraints.

A run with penalty 1e6 was started and stopped by us before it finished, to save time.

**Changes after the first version of the files**: qpax is fixed to 0.1.4 (the version that was installed before), `check_relaxation.py` and the mode `relax` are new.

**Final test**, from a fresh clone of this branch: the image builds, the default demo gives the same values in 2 minutes 16 seconds (`RESULT: FAIL` because of B1), and `relax` gives the released, 300-iteration, hard and ideal-joint rows of the last table again in 21 minutes. After it only this log was changed.
