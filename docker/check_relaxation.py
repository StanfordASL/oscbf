"""Extra test, not part of criterion.txt: does the relaxed QP cause the clutter violations?

Repeats cluttered_tabletop.py (same scenes and target as run_sim.py) with another
penalty on the slack (cbfpy's default is 1e3), with more solver iterations (qpax stops
at 30) or with hard constraints, all set from outside. --ideal replaces PyBullet's joint motors by q += u * dt, so that a commanded
joint velocity is always reached (velocity control only).
"""

import argparse
import functools
import os

import jax
import jax.numpy as jnp
import numpy as np
import qpax
from cbfpy import CBF

import run_sim
import evaluate
from oscbf.core.controllers import PoseTaskTorqueController
from oscbf.core.manipulation_env import ManipulationEnv
from oscbf.core.manipulator import load_panda
from oscbf.examples import cluttered_tabletop as clutter

authors_from_config = CBF.from_config.__func__


def set_relaxation(penalty, max_iter):
    """penalty None: hard constraints."""
    def from_config(cls, config):
        config.relax_cbf = penalty is not None
        if penalty is not None:
            config.cbf_relaxation_penalty = float(penalty)
        cbf = authors_from_config(cls, config)
        if max_iter is not None:
            solver = qpax.solve_qp if penalty is None else qpax.solve_qp_elastic
            cbf.qp_solver = jax.jit(functools.partial(solver, max_iter=max_iter))
        return cbf

    CBF.from_config = classmethod(from_config)


def patch_motors(ideal):
    apply, step = ManipulationEnv.apply_control, ManipulationEnv.step
    count = {"bad": 0}

    def apply_control(self, u):
        if not np.all(np.isfinite(u)):
            count["bad"] += 1
            u = np.zeros_like(u)
        self.last = (self.get_joint_state()[:7], u)
        apply(self, u)

    def ideal_step(self):
        step(self)
        q, u = self.last
        for i in range(self.num_joints):
            self.client.resetJointState(self.robot, i, q[i] + u[i] * self.dt, u[i])

    ManipulationEnv.apply_control = apply_control
    if ideal:
        ManipulationEnv.step = ideal_step

    def restore():
        ManipulationEnv.apply_control, ManipulationEnv.step = apply, step

    return count, restore


class Probe:
    """Stands in for the CBF and returns everything the solver knows."""

    def __init__(self, cbf):
        self.cbf = cbf

    def safety_filter(self, z, u_nom):
        P, q, A, b, G, h = self.cbf.qp_data(z, u_nom)
        n = self.cbf.num_cbf
        if self.cbf.relax_cbf:
            out = self.cbf.qp_solver(P, q, G, h, self.cbf.cbf_relaxation_penalty,
                                     solver_tol=self.cbf.solver_tol)
        else:
            out = self.cbf.qp_solver(P, q, A, b, G, h, solver_tol=self.cbf.solver_tol)
        # largest amount by which the solution misses a barrier row, and a control limit
        miss = G @ out[0] - h
        return out[-2], out[-1], miss[:n].max(), miss[n:].max()


def solver_report(d, method):
    robot = load_panda()
    cls = clutter.CollisionsConfig if method == "torque" else clutter.CollisionsVelocityConfig
    cbf = Probe(CBF.from_config(cls(robot, .1, d["obs_pos"], d["obs_rad"])))
    if method == "torque":
        osc = PoseTaskTorqueController(
            n_joints=7, kp_task=np.array([50.] * 3 + [20.] * 3),
            kd_task=np.array([20.] * 3 + [10.] * 3), kp_joint=10., kd_joint=5.,
            tau_min=None, tau_max=None)
        compute = clutter.compute_torque_control
    else:
        osc, compute = run_sim.velocity_controller(), clutter.compute_velocity_control
    out = jax.jit(lambda z, t: jax.lax.map(lambda x: compute(robot, osc, cbf, x[0], x[1]), (z, t)))(
        jnp.asarray(d["z"][:-1]), jnp.asarray(d["des"]))
    return [np.asarray(x) for x in out]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="velocity", choices=["velocity", "torque"])
    p.add_argument("--penalty", type=float, default=1e3)
    p.add_argument("--max-iter", type=int, help="solver iterations (qpax: 30)")
    p.add_argument("--hard", action="store_true")
    p.add_argument("--ideal", action="store_true")
    p.add_argument("--bodies", type=int, default=50)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--dt", type=float)
    a = p.parse_args()
    if a.ideal and a.method == "torque":
        p.error("--ideal is for velocity control")
    set_relaxation(None if a.hard else a.penalty, a.max_iter)
    tag = f"{a.method}_{'hard' if a.hard else f'penalty{a.penalty:g}'}{'_ideal' if a.ideal else ''}"
    tag += "" if a.max_iter is None else f"_iter{a.max_iter}"
    tag += "" if a.dt is None else f"_dt{a.dt:g}"
    lows = []
    for seed in range(a.seeds):
        out = os.path.join(os.environ.get("OUT_DIR", "."), f"relax_{tag}_n{a.bodies}_s{seed}.npz")
        count, restore = patch_motors(a.ideal)
        np.random.seed(seed)
        try:
            run_sim.run(clutter.main, out, 10.0, run_sim.clutter_target, True, a.dt,
                        control_method=a.method, num_bodies=a.bodies)
        finally:
            restore()
        d = np.load(out)
        _, _, ee, c, r = evaluate.kinematics(d["z"][:, :7])
        h = np.minimum(evaluate.clearance(c, r, d["obs_pos"], d["obs_rad"]).min(1),
                       (c[:, :, 2] - r - .1).min(1))
        ok, iters, miss, miss_u = solver_report(d, a.method)
        lows.append(h.min())
        text = (f"[relax] {tag} seed {seed}: min h {1e3 * h.min():+.2f} mm, start {1e3 * h[0]:+.1f} mm, "
                f"solver not converged {int((ok == 0).sum())}/{len(ok)}, non-finite commands {count['bad']}, "
                f"barrier rows missed by more than 1 mm/s {int((miss > 1e-3).sum())} "
                f"(max {np.nanmax(miss):.4g}), limits missed by {np.nanmax(miss_u):.2g}")
        err = np.linalg.norm(ee[:-1] - d["des"][:, :3], axis=1)
        text += f", tracking median {1e3 * np.median(err):.0f} mm"
        if a.method == "velocity":
            gap = np.abs(d["z"][1:, 7:] - d["u"]).max(1)
            text += f", joint speed off command by > 0.05 rad/s in {int((gap > .05).sum())} steps (max {np.nanmax(gap):.2f})"
        print(text, flush=True)
        jax.clear_caches()
    print(f"[relax] {tag} n={a.bodies}: lowest {1e3 * min(lows):+.2f} mm, scenes beyond 1 mm "
          f"{sum(v < -1e-3 for v in lows)}/{len(lows)}")


if __name__ == "__main__":
    main()
