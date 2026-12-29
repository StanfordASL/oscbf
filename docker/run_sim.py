"""Run the authors' example scripts headless, with scripted targets, and log the states.

The main() of each example is called unmodified. Only the simulator front end is
replaced: DIRECT mode instead of the GUI, no real-time sleep, a scripted target
instead of the mouse, and a stop after a fixed number of steps.
"""

import argparse
import os

import jax
import jax.numpy as jnp
import numpy as np
import pybullet
from cbfpy import CBF

pybullet.GUI = pybullet.DIRECT

from oscbf.core.controllers import PoseTaskVelocityController  # noqa: E402
from oscbf.core.manipulation_env import FrankaVelocityControlEnv, ManipulationEnv  # noqa: E402
from oscbf.core.oscbf_configs import OSCBFVelocityConfig  # noqa: E402
from oscbf.examples import cluttered_tabletop, dynamic_motion  # noqa: E402
from oscbf.examples import multiple_safety_conditions as multi  # noqa: E402

R_DOWN = np.diag([1.0, -1.0, -1.0])
GROUPS = {"ee": (0, 6), "joint": (6, 20), "singularity": (20, 21),
          "collision": (21, 42), "wholebody": (42, 168)}
AuthorsCombined = multi.CombinedConfig
authors_filter = CBF.safety_filter

# Our unsafe targets: x, y, z, yaw. Each is approached in 1 s and held for 2 s.
WAYPOINTS = {
    "ee": [(0, 0, .5, 0), (1, 0, .5, 0), (.45, -.5, .5, 0), (.45, .5, .5, 0),
           (.45, 0, 0, 0), (.45, 0, 1, 0)],
    "joint": [(.5, 0, .5, 2), (.5, 0, .5, 3.6), (.5, 0, .5, 1.8), (.5, 0, .5, 0),
              (.5, 0, .5, -2), (.5, 0, .5, -3.6)],
    "singularity": [(1.2, 0, .5, 0), (.5, 0, .5, 0), (.9, -.6, .8, 0)],
    "collision": [(.5, .5, .5, 0), (.5, 0, .5, 0), (.75, .6, .45, 0)],
    "wholebody": [(1, 0, .5, 0), (.4, -.8, .5, 0), (.4, .8, .5, 0), (.4, 0, -.3, 0),
                  (.3, 0, 1.4, 0)],
}
WAYPOINTS["all"] = [w for g in ("ee", "singularity", "collision", "wholebody", "joint")
                    for w in WAYPOINTS[g] + [(.5, 0, .5, 0)]]


class Finished(Exception):
    """Raised by the patched step() to leave the endless loop of the examples."""


def smooth(s):
    s = np.clip(s, 0.0, 1.0)
    return s**3 * (10 - 15 * s + 6 * s**2)


def waypoint_target(points):
    pts = np.array([(.5, 0, .5, 0)] + list(points), float)

    def pose(t):
        i = min(int(t // 3), len(pts) - 2)
        return pts[i] + (pts[i + 1] - pts[i]) * smooth(t - 3 * i)

    return pose


def clutter_target(t):
    """Our sweep through the volume where the obstacles are."""
    path = np.array([.5 + .2 * np.sin(1.1 * t), .3 * np.sin(.7 * t),
                     .22 + .1 * np.cos(1.7 * t), 0.0])
    start = np.array([.45, 0, .45, 0])
    return start + (path - start) * smooth(t)


def as_state(pose, t):
    p = pose(t)
    v = (pose(t + 1e-4) - pose(max(t - 1e-4, 0))) / (1e-4 + min(t, 1e-4))
    c, s = np.cos(p[3]), np.sin(p[3])
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R_DOWN
    return np.array([*p[:3], *rot.ravel(), *v[:3], 0, 0, v[3]])


def run(main, out, seconds, pose=None, use_filter=True, dt=None, **kwargs):
    log = {"z": [], "u": [], "des": []}
    env_ref = []
    saved = {n: getattr(ManipulationEnv, n)
             for n in ("__init__", "get_desired_ee_state", "apply_control", "step")}

    def init(self, *a, **k):
        if dt is not None:
            k["timestep"] = dt
        k["real_time"] = False
        saved["__init__"](self, *a, **k)
        env_ref.append(self)

    def desired(self):
        d = as_state(pose, self.t) if pose else saved["get_desired_ee_state"](self)
        log["des"].append(d)
        return d

    def control(self, u):
        log["z"].append(self.get_joint_state())
        log["u"].append(np.asarray(u))
        saved["apply_control"](self, np.asarray(u, dtype=float))

    def step(self):
        saved["step"](self)
        if self.t >= seconds - 1e-9:
            log["z"].append(self.get_joint_state())
            raise Finished

    patches = {"__init__": init, "get_desired_ee_state": desired,
               "apply_control": control, "step": step}
    for name, fn in patches.items():
        setattr(ManipulationEnv, name, fn)
    CBF.safety_filter = authors_filter if use_filter else (lambda self, z, u, *a: u)
    try:
        main(**kwargs)
    except Finished:
        pass
    finally:
        for name, fn in saved.items():
            setattr(ManipulationEnv, name, fn)
        CBF.safety_filter = authors_filter
    env = env_ref[0]
    pos = np.zeros((0, 3)) if env.collision_positions is None else env.collision_positions
    rad = np.zeros(0) if env.collision_radii is None else env.collision_radii
    links = [env.client.getLinkState(env.robot, i, computeForwardKinematics=True)[4]
             for i in range(env.num_joints)]
    np.savez_compressed(out, dt=env.dt, obs_pos=pos, obs_rad=rad, links=links,
                        **{k: np.array(v) for k, v in log.items()})
    env.client.disconnect()
    jax.clear_caches()
    print("[sim]", os.path.basename(out), len(log["u"]), "steps", flush=True)


def torque_config(group):
    lo, hi = GROUPS.get(group, (0, 168))

    @jax.tree_util.register_static
    class Subset(AuthorsCombined):
        def h_2(self, z, **kwargs):
            return AuthorsCombined.h_2(self, z)[lo:hi]

    return Subset


def velocity_config(group):
    lo, hi = GROUPS.get(group, (0, 168))

    @jax.tree_util.register_static
    class SubsetVelocity(OSCBFVelocityConfig):
        def __init__(self, robot, pos_min, pos_max, obs_pos, obs_rad, wb_min, wb_max):
            self.pos_min, self.pos_max = np.asarray(pos_min), np.asarray(pos_max)
            self.q_min, self.q_max = robot.joint_lower_limits, robot.joint_upper_limits
            self.singularity_tol = 1e-3
            self.collision_positions = np.atleast_2d(obs_pos)
            self.collision_radii = np.ravel(obs_rad)
            self.whole_body_pos_min = np.asarray(wb_min)
            self.whole_body_pos_max = np.asarray(wb_max)
            super().__init__(robot)

        def h_1(self, z, **kwargs):
            return AuthorsCombined.h_2(self, z)[lo:hi]

        def alpha(self, h):
            return 10.0 * h

    return SubsetVelocity


def velocity_controller():
    """Gains of the authors' velocity controller in the two other examples."""
    return PoseTaskVelocityController(
        n_joints=7, kp_task=np.array([50.0] * 3 + [20.0] * 3), kp_joint=10.0,
        qdot_min=None, qdot_max=None)


def run_multi(out, group, method, use_filter=True, dt=None):
    saved = (multi.CombinedConfig, multi.FrankaTorqueControlEnv, multi.compute_control)
    if method == "torque":
        if group != "all":
            multi.CombinedConfig = torque_config(group)
    else:
        multi.CombinedConfig = velocity_config(group)
        multi.FrankaTorqueControlEnv = FrankaVelocityControlEnv
        ctrl = velocity_controller()
        multi.compute_control = lambda robot, _, cbf, z, d: (
            dynamic_motion.compute_velocity_control(robot, ctrl, cbf, jnp.asarray(z), d))
    points = WAYPOINTS[group]
    try:
        run(multi.main, out, 3.0 * len(points), waypoint_target(points), use_filter, dt)
    finally:
        multi.CombinedConfig, multi.FrankaTorqueControlEnv, multi.compute_control = saved


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["multi", "dynamic", "clutter"])
    p.add_argument("--method", default="torque")
    p.add_argument("--groups", nargs="+", default=["all"])
    p.add_argument("--bodies", type=int, default=20)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--dt", type=float)
    a = p.parse_args()
    out = os.environ.get("OUT_DIR", ".")
    for on in (True, False):
        tag = f"{a.method}_{'on' if on else 'off'}"
        if a.part == "multi":
            for g in a.groups:
                suffix = "" if a.dt is None else f"_dt{a.dt:g}"
                run_multi(f"{out}/multi_{g}{suffix}_{tag}.npz", g, a.method, on, a.dt)
        elif a.part == "dynamic":
            run(dynamic_motion.main, f"{out}/dynamic_{tag}.npz", 10.0, use_filter=on,
                control_method=a.method)
        else:
            for seed in range(a.seeds):
                np.random.seed(seed)
                run(cluttered_tabletop.main, f"{out}/clutter_n{a.bodies}_s{seed}_{tag}.npz",
                    10.0, clutter_target, on, a.dt, control_method=a.method,
                    num_bodies=a.bodies)


if __name__ == "__main__":
    main()
