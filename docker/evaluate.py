"""Score the logged states with our own kinematics (no code of the controller used)."""

import glob
import json
import os
import re
import xml.etree.ElementTree as ET  # nosec B405 - reads only the bundled URDF

import numpy as np
import pybullet

from oscbf.assets import ASSETS_DIR
from oscbf.core.franka_collision_model import franka_collision_data as MODEL

URDF = os.path.join(str(ASSETS_DIR), "franka_panda/panda.urdf")
OUT = os.environ.get("OUT_DIR", ".")
TOL = {"singularity": 1e-4}
EE_MIN, EE_MAX = np.array([.15, -.25, .25]), np.array([.75, .25, .75])
WB_MIN, WB_MAX = np.array([-.5, -.5, 0]), np.array([.75, .5, 1.0])


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def load_joints():
    joints = []
    for j in ET.parse(URDF).getroot().findall("joint"):  # nosec B314
        if j.get("type") == "revolute":
            o, lim = j.find("origin"), j.find("limit")
            joints.append((rpy(*map(float, o.get("rpy").split())),
                           np.array(list(map(float, o.get("xyz").split()))),
                           float(lim.get("lower")), float(lim.get("upper"))))
    return joints


JOINTS = load_joints()
Q_LO, Q_HI = np.array([j[2] for j in JOINTS]), np.array([j[3] for j in JOINTS])


def kinematics(q):
    """Joint origins, axes, tool point and the 21 spheres for states q (T, 7)."""
    n = len(q)
    rot, pos = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3))
    origins, axes, centres, radii = [], [], [], []
    for i, (r0, p0, _, _) in enumerate(JOINTS):
        pos = pos + rot @ p0
        c, s = np.cos(q[:, i]), np.sin(q[:, i])
        rz = np.zeros((n, 3, 3))
        rz[:, 0, 0], rz[:, 0, 1], rz[:, 1, 0], rz[:, 1, 1], rz[:, 2, 2] = c, -s, s, c, 1
        rot = rot @ r0 @ rz
        origins.append(pos)
        axes.append(rot[:, :, 2])
        for p, r in zip(MODEL["positions"][i], MODEL["radii"][i]):
            centres.append(pos + rot @ np.array(p, float))
            radii.append(r)
    ee = pos + rot @ np.array([0, 0, .216])
    return np.stack(origins, 1), np.stack(axes, 1), ee, np.stack(centres, 1), np.array(radii)


def clearance(centres, radii, obs_pos, obs_rad):
    if len(obs_rad) == 0:
        return np.full((len(centres), 1), np.inf)
    d = np.linalg.norm(centres[:, :, None] - obs_pos[None, None], axis=-1)
    return (d - radii[None, :, None] - obs_rad[None, None]).reshape(len(centres), -1)


def multi_groups(q, obs_pos, obs_rad):
    org, ax, ee, c, r = kinematics(q)
    jac = np.concatenate([np.cross(ax, ee[:, None] - org), ax], axis=2).transpose(0, 2, 1)
    mu = np.sqrt(np.maximum(np.linalg.det(jac @ jac.transpose(0, 2, 1)), 0))
    return {
        "ee": np.concatenate([EE_MAX - ee, ee - EE_MIN], 1).min(1),
        "joint": np.concatenate([Q_HI - q, q - Q_LO], 1).min(1),
        "singularity": mu - 1e-3,
        "collision": clearance(c, r, obs_pos, obs_rad).min(1),
        "wholebody": np.minimum((WB_MAX - c - r[:, None]).min((1, 2)),
                                (c - r[:, None] - WB_MIN).min((1, 2))),
    }


def mesh_clearance(q, obs_pos, obs_rad):
    """PyBullet distance between the Franka collision meshes and the obstacles."""
    cid = pybullet.connect(pybullet.DIRECT)
    robot = pybullet.loadURDF(URDF, useFixedBase=True, physicsClientId=cid)
    active = [i for i in range(pybullet.getNumJoints(robot, physicsClientId=cid))
              if pybullet.getJointInfo(robot, i, physicsClientId=cid)[2] == 0]
    balls = [pybullet.createMultiBody(0, pybullet.createCollisionShape(
        pybullet.GEOM_SPHERE, radius=float(r), physicsClientId=cid),
        basePosition=list(map(float, p)), physicsClientId=cid)
        for p, r in zip(obs_pos, obs_rad)]
    best = (np.inf, "-")
    for row in q[::20]:
        for j, v in zip(active, row):
            pybullet.resetJointState(robot, j, float(v), physicsClientId=cid)
        for b in balls:
            for c in pybullet.getClosestPoints(robot, b, 0.05, physicsClientId=cid):
                if c[3] >= 0:
                    link = pybullet.getJointInfo(robot, c[3], physicsClientId=cid)[12].decode()
                    best = min(best, (c[8], link))
    pybullet.disconnect(cid)
    return best


def main():
    res, checks, fk_err = {}, {}, 0.0

    def check(name, ok, text):
        checks.setdefault(name, []).append(bool(ok))
        print(f"[{name}] {'ok  ' if ok else 'FAIL'} {text}")

    line = {}
    clutter = {}
    for f in sorted(glob.glob(f"{OUT}/*.npz")):
        name = os.path.basename(f)[:-4]
        d = np.load(f)
        q, on = d["z"][:, :7], name.endswith("_on")
        org, _, ee, c, r = kinematics(q)
        fk_err = max(fk_err, np.abs(org[-1] - d["links"][:7]).max())
        rec = {"steps": len(d["u"]), "finite": bool(np.isfinite(d["z"]).all())}
        if name.startswith("multi"):
            h = multi_groups(q, d["obs_pos"], d["obs_rad"])
            group = name.split("_")[1]
            rec["min_h"] = {k: float(v.min()) for k, v in h.items()}
            rec["start_h"] = {k: float(v[0]) for k, v in h.items()}
            watched = list(h) if group == "all" else [group]
            text = f"{name}: " + ", ".join(f"{k} {rec['min_h'][k]:+.5f}" for k in watched)
            safe = all(rec["min_h"][k] >= -TOL.get(k, 1e-3) for k in watched)
            if "_dt" in name:
                print("[info]     ", text)
            elif on:
                check("A1" if group == "all" else "A2", safe, text)
                if group != "all":
                    lim = .005 if group == "singularity" else .01
                    check("A2", rec["min_h"][group] <= lim, f"{name}: boundary reached")
            elif group != "all":
                bad = rec["min_h"][group]
                check("A3", bad <= 0 if group == "joint" else bad < -TOL.get(group, 1e-3), text)
            else:
                print("[info]     ", text)
        elif name.startswith("dynamic"):
            box = np.concatenate([np.array([.65, .25, .65]) - ee,
                                  ee - np.array([.25, -.25, .25])], 1).min(1)
            t = np.arange(len(ee)) * float(d["dt"])
            late = t >= 2 * 2 * np.pi / 5
            dev = np.hypot(ee[:, 1], ee[:, 2] - .45)[late]
            goal = np.clip(.55 + .25 * np.sin(5 * t), .25, .65)
            rec.update(min_h=float(box.min()), start_h=float(box[0]),
                       line_max=float(dev.max()), line_rms=float(np.sqrt((dev**2).mean())),
                       x_rms_to_clipped_target=float(np.sqrt(((ee[:, 0] - goal)[late]**2).mean())))
            first = int(np.argmax(box >= 0))
            rec.update(first_inside_s=float(t[first]), min_h_after_entry=float(box[first:].min()))
            print(f"[info]      {name}: starts at h {box[0]:+.5f}, enters the box at {t[first]:.3f} s, "
                  f"min h afterwards {box[first:].min():+.6f}")
            text = f"{name}: min h {box.min():+.5f} m, line max {1e3*dev.max():.1f} mm, rms {1e3*rec['line_rms']:.1f} mm"
            if on:
                line[name] = rec["line_max"]
                check("B1", box.min() >= -1e-3, text)
            else:
                check("B3", box.min() < -.05, text)
        else:
            h = np.minimum(clearance(c, r, d["obs_pos"], d["obs_rad"]).min(1),
                           (c[:, :, 2] - r - .1).min(1))
            err = np.linalg.norm(ee[:-1] - d["des"][:, :3], axis=1)
            rec.update(min_h=float(h.min()), start_h=float(h[0]),
                       below_zero=float((h < 0).mean()), err_median=float(np.median(err)))
            if on and len(d["obs_rad"]):
                rec["mesh_min"], rec["mesh_link"] = mesh_clearance(q, d["obs_pos"], d["obs_rad"])
            m = re.match(r"clutter_n(\d+)_s(\d+)_(\w+)_(on|off)", name)
            clutter.setdefault((int(m[1]), m[3], on), []).append((int(m[2]), rec))
        if not rec["finite"]:
            check("finite", False, name)
        res[name] = rec
    off_bad = []
    for (n, method, on), runs in sorted(clutter.items()):
        valid = [(s, x) for s, x in runs if x["start_h"] >= 0]
        excluded = [s for s, x in runs if x["start_h"] < 0]
        lows = [x["min_h"] for _, x in valid]
        text = (f"clutter n={n} {method} filter {'on ' if on else 'off'}: {len(valid)} runs, "
                f"min h {min(lows, default=np.nan):+.5f}, strictly negative "
                f"{sum(v < 0 for v in lows)}, below -1 mm {sum(v < -1e-3 for v in lows)}, "
                f"excluded seeds {excluded}")
        if on:
            mesh = [(x["mesh_min"], x["mesh_link"]) for _, x in valid if "mesh_min" in x]
            text += (f", tracking median {1e3*np.median([x['err_median'] for _, x in valid]):.0f} mm"
                     f", mesh min {min(mesh, default='-')}, runs with mesh below -1 mm "
                         f"{sum(v[0] < -1e-3 for v in mesh)}")
            check("C1", bool(lows) and min(lows) >= -1e-3, text)
        else:
            print("[info]     ", text)
            if n >= 10:
                off_bad += [v < -.01 for v in lows]
    if off_bad:
        check("C2", np.mean(off_bad) >= .9, f"control: {sum(off_bad)}/{len(off_bad)} runs penetrate > 1 cm")
    if len(line) == 2:
        ratio = line["dynamic_velocity_on"] / line["dynamic_torque_on"]
        check("B2", ratio >= 2, f"line deviation velocity / torque = {ratio:.1f}")
    print(f"[info] own kinematics against PyBullet link frames: {1e3*fk_err:.4f} mm")
    if os.path.exists(f"{OUT}/speed.json"):
        with open(f"{OUT}/speed.json", encoding="utf-8") as fh:
            sp = json.load(fh)
        med = {k: float(np.median([r[0] for r in v])) for k, v in sp["runs"].items()}
        for k, v in sp["runs"].items():
            print(f"[speed] {k:28s} mean {med[k]:6.3f} kHz (runs {[round(r[0], 3) for r in v]}), "
                  f"5th pct {np.median([r[1] for r in v]):6.3f}")
        for m in ("velocity", "torque"):
            check("D1", med[f"{m}_collision"] > med[f"{m}_wholebody"] > med[f"{m}_all"], f"{m}: 21 > 126 > 168")
            want = {"velocity": 3.24 / 9.49, "torque": 2.94 / 7.17}[m]
            got = med[f"{m}_all"] / med[f"{m}_ee"]
            check("D2", 1 / 1.5 <= got / want <= 1.5, f"{m}: ratio 168/6 = {got:.3f} (paper {want:.3f})")
            check("D3", med[f"{m}_all"] > 1, f"{m}, 168: {med[f'{m}_all']:.3f} kHz")
        for g in ("singularity", "ee", "joint", "collision", "wholebody", "all"):
            check("D1", med[f"velocity_{g}"] > med[f"torque_{g}"], f"{g}: velocity > torque")
        check("D3", med["torque_clutter_420"] > 1, f"torque, 420: {med['torque_clutter_420']:.3f} kHz")
        check("D3", med["velocity_clutter_1071"] > .1, f"velocity, 1071: {med['velocity_clutter_1071']:.3f} kHz")
    with open(f"{OUT}/scores.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    summary = {k: all(v) for k, v in sorted(checks.items())}
    print("[demo] checks:", " ".join(f"{k}={'pass' if v else 'FAIL'}" for k, v in summary.items()))
    print("[demo] RESULT:", "PASS" if summary and all(summary.values()) else "FAIL")


if __name__ == "__main__":
    main()
