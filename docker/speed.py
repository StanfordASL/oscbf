"""Table II and Fig. 4: frequency of the whole controller, JIT compilation excluded.

Same procedure as test/test_speed.py (its random states, targets and gains); that
file covers only two torque cases, the other configurations are assembled here.
"""

import json
import os
import sys
import time

import jax
import numpy as np
from cbfpy import CBF

from oscbf.core.manipulator import load_panda
from oscbf.examples import cluttered_tabletop as clutter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "test"))
import run_sim  # noqa: E402
import test_speed  # noqa: E402

BOX = ([.15, -.25, .25], [.75, .25, .75])
WB = ([-.5, -.5, 0.0], [.75, .5, 1.0])
REPEATS = 3


def measure(controller, states, targets):
    fn = jax.jit(controller)
    fn(states[0], targets[0]).block_until_ready()
    times = np.empty(len(states) - 1)
    for i in range(1, len(states)):
        t0 = time.perf_counter()
        fn(states[i], targets[i]).block_until_ready()
        times[i - 1] = time.perf_counter() - t0
    return 1e-3 / times.mean(), 1e-3 / np.percentile(times, 95)


def main():
    robot = load_panda()
    sampler = test_speed.OSCBFTorqueControlTest("ee_safe_set")
    states, targets = sampler.sample_joint_states(10000), sampler.sample_ee_states(10000)
    vel = run_sim.velocity_controller()
    cases = {}

    def add(name, cbf, method, compute, n):
        osc = sampler.osc_controller if method == "torque" else vel
        cases[name] = (lambda z, d: compute(robot, osc, cbf, z, d), n)

    for g in ("singularity", "ee", "joint", "collision", "wholebody", "all"):
        for method, make, compute in (
                ("velocity", run_sim.velocity_config, clutter.compute_velocity_control),
                ("torque", run_sim.torque_config, clutter.compute_torque_control)):
            cfg = make(g)(robot, *BOX, np.array([[.5, .5, .5]]), np.array([.3]), *WB)
            add(f"{method}_{g}", CBF.from_config(cfg), method, compute, 10000)
    cases["torque_ee_authors_test"] = (sampler.controller, 10000)
    np.random.seed(0)
    pos = np.random.uniform([.2, -.4, .1], [.8, .4, .3], size=(50, 3))
    rad = np.random.uniform(.01, .1, size=50)
    for n in (0, 5, 10, 19, 30, 50):
        for method, cls, compute in (
                ("velocity", clutter.CollisionsVelocityConfig, clutter.compute_velocity_control),
                ("torque", clutter.CollisionsConfig, clutter.compute_torque_control)):
            cbf = CBF.from_config(cls(robot, .1, pos[:n], rad[:n]))
            add(f"{method}_clutter_{21 * (n + 1)}", cbf, method, compute, 2000)
    runs, load = {k: [] for k in cases}, []
    for _ in range(REPEATS):
        load.append(os.getloadavg())
        for name, (fn, n) in cases.items():
            runs[name].append(measure(fn, states[:n], targets[:n]))
            print("[speed]", name, runs[name][-1], flush=True)
        jax.clear_caches()
    load.append(os.getloadavg())
    with open(os.path.join(os.environ.get("OUT_DIR", "."), "speed.json"), "w", encoding="utf-8") as fh:
        json.dump({"runs": runs, "load": load}, fh, indent=1)
    print("[speed] load averages:", load)


if __name__ == "__main__":
    main()
