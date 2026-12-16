"""Smooth straight-line paths through several points, without stopping at the points between.

GrArm.move_ik(straight=True) goes to one point, its timing spread evenly over the path's points: full speed from the
first point to the last, and a stop at the end of every line. follow() here takes several points (each with the speed of
the line that ends there), asks MoveIt for each line from where the previous one ends (/compute_cartesian_path, its
start_state set), joins them into one trajectory and times it with a trapezoid: speeding up at ACCEL_M_S2, each line at
most its speed, slowing down at ACCEL_M_S2 before a slower line and before the end. The points carry velocities too,
so the controller's spline is smooth. Where a joint would go faster than JOINT_SPEED_SHARE of its limit, the path
slows down there (joint_speed_caps), not along its whole length.

    from gr_blocks_ros.arm.smooth_path import follow, tip_pose
    follow(arm, [tip_pose(tip1, roll, tip_m) + (0.35,), tip_pose(tip2, roll, tip_m) + (0.08,)])   # blocks

A turn of the hand counts as ROT_M_PER_RAD of length per radian (a turn alone takes time too).
"""
import math
import threading

import numpy as np

ACCEL_M_S2 = 0.6  # along the path
ROT_M_PER_RAD = 0.08  # a turn of the hand, as length along the path
JOINT_SPEED_SHARE = 0.5  # of each joint's velocity limit
JOINT_LIMITS = (1.3963, 1.3963, 1.3963, 1.3963, 1.2218, 1.2218, 1.2218)  # rad/s, kortex gen3 7 dof joint_limits.yaml
MIN_DS = 1e-6
VERBOSE = False  # print each path's length, time and joint travel


def tip_pose(tip, roll, tip_m):
    """(end_effector_link position, quaternion) that puts the fingertip at `tip`, pointing straight down, turned by
    `roll` (as table_calibrate.Toucher.go)."""
    from gr_blocks_ros.arm.gr_arm import _aim_quaternion
    ee = np.asarray(tip, float) + np.array([0.0, 0.0, tip_m])
    return ee, tuple(_aim_quaternion(ee, ee + np.array([0.0, 0.0, -1.0]), roll))


def quat_angle(q1, q2):
    """The angle (rad) between two orientations (quaternions x y z w)."""
    d = abs(float(np.dot(q1, q2)))
    return 2.0 * math.acos(min(1.0, d))


def segment_lengths(start, waypoints):
    """The path length of each line: its translation, or its turn * ROT_M_PER_RAD if that is more.
    start = (position, quaternion); waypoints = [(position, quaternion, speed)]."""
    out, (p0, q0) = [], start
    for p, q, _ in waypoints:
        out.append(max(float(np.linalg.norm(np.subtract(p, p0))), quat_angle(q0, q) * ROT_M_PER_RAD))
        p0, q0 = p, q
    return out


def time_profile(s, vmax, accel=ACCEL_M_S2):
    """Times (s) at the path positions s (increasing, m) for speed limits vmax (per position: the speed of the line
    that ends there; a point is held to the slower of its two lines), starting and ending at rest, speeding up and slowing down at `accel` (a trapezoid)."""
    s, vmax = np.asarray(s, float), np.asarray(vmax, float)
    n = len(s)
    v = vmax.copy()
    v[:-1] = np.minimum(vmax[:-1], vmax[1:])  # a point between two lines: the slower one's speed
    v[0] = v[-1] = 0.0
    for i in range(1, n):  # forward: speeding up
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * accel * (s[i] - s[i - 1])))
    for i in range(n - 2, -1, -1):  # backward: slowing down
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * accel * (s[i + 1] - s[i])))
    t = np.zeros(n)
    for i in range(1, n):
        ds = s[i] - s[i - 1]
        vm = v[i - 1] + v[i]
        t[i] = t[i - 1] + (2 * ds / vm if vm > 1e-9 else math.sqrt(4 * max(ds, MIN_DS) / accel))
    return t


def joint_velocities(rows, t):
    """Per point, the joints' velocities (finite differences; at rest at both ends)."""
    q = np.asarray(rows, float)
    v = np.zeros_like(q)
    if len(q) > 2:
        v[1:-1] = (q[2:] - q[:-2]) / (t[2:] - t[:-2])[:, None]
    return v


def joint_speed_caps(s, rows, share=JOINT_SPEED_SHARE, limits=JOINT_LIMITS):
    """Per point (the line from the point before), the path speed at which no joint goes faster than share * its
    limit there: the path slows down only where the joints turn a lot (a wrist turn), not along its whole length."""
    q = np.asarray(rows, float)
    ds = np.diff(np.asarray(s, float))
    dq = np.abs(np.diff(q, axis=0))
    rate = share * np.asarray(limits[:q.shape[1]])
    with np.errstate(divide="ignore"):
        caps = np.min(np.where(dq > 1e-9, ds[:, None] * rate / np.maximum(dq, 1e-12), np.inf), axis=1)
    return np.concatenate([[np.inf], caps])


def fit_joint_limits(rows, t, share=JOINT_SPEED_SHARE, limits=JOINT_LIMITS):
    """t stretched (if needed) so that no joint goes faster than share * its limit between two points."""
    q = np.asarray(rows, float)
    dt = np.diff(t)
    if len(dt) == 0:
        return t
    speed = np.abs(np.diff(q, axis=0)) / np.maximum(dt, 1e-9)[:, None]
    f = float(np.max(speed / (share * np.asarray(limits[:q.shape[1]]))))
    return t * max(1.0, f)


def _call(client, req, timeout=10.0):
    """A service call from a thread that is not the node's executor (the arm spins in its own thread)."""
    done = threading.Event()
    fut = client.call_async(req)
    fut.add_done_callback(lambda _: done.set())
    if not done.wait(timeout):
        raise RuntimeError("no answer from /compute_cartesian_path")
    return fut.result()


def follow(arm, waypoints, collision=False, accel=ACCEL_M_S2, timeout=120.0):
    """Move the end effector from where it is through `waypoints` [(position, quaternion, speed m/s)] along straight
    lines, without stopping between them; blocks. Raises RuntimeError if a line is not feasible or the move fails."""
    from moveit_msgs.srv import GetCartesianPath
    from geometry_msgs.msg import Pose
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from gr_blocks_ros.arm.gr_arm import ARM_JOINTS, EE_LINK, MoveHandle, _continuous_tracks, _duration
    if not waypoints:
        return
    if not arm._cartesian.wait_for_service(timeout_sec=10.0):
        raise RuntimeError("no /compute_cartesian_path: is move_group running?")
    start = arm.ee_pose()
    lengths = segment_lengths(start, waypoints)
    q_now = [arm._joints[j] for j in ARM_JOINTS]
    rows, s, vmax = [list(q_now)], [0.0], [0.0]
    s0 = 0.0
    for (p, q, speed), length in zip(waypoints, lengths):
        if length < 1e-4:
            continue
        req = GetCartesianPath.Request()
        req.group_name = "manipulator"
        req.link_name = EE_LINK
        req.header.frame_id = "base_link"
        req.max_step = 0.01
        req.avoid_collisions = bool(collision)
        req.start_state.joint_state.name = list(ARM_JOINTS)
        req.start_state.joint_state.position = [float(v) for v in rows[-1]]
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = (float(v) for v in p)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (float(v) for v in q)
        req.waypoints = [pose]
        res = _call(arm._cartesian, req)
        if res.fraction < 0.99:
            raise RuntimeError(f"straight line only {res.fraction:.0%} feasible (collision or limits)")
        pts = res.solution.joint_trajectory.points
        names = list(res.solution.joint_trajectory.joint_names)
        idx = [names.index(j) for j in ARM_JOINTS]
        seg = [[pt.positions[i] for i in idx] for pt in pts[1:]]  # its first point is the start
        for k, row in enumerate(seg):
            rows.append(row)
            s.append(s0 + length * (k + 1) / len(seg))  # MoveIt steps evenly along a line
            vmax.append(speed)
        s0 += length
    if len(rows) < 2:
        return
    rows = _continuous_tracks(rows)
    t = time_profile(s, np.minimum(vmax, joint_speed_caps(s, rows)), accel)
    t_path = t[-1]
    t = fit_joint_limits(rows, t)
    if VERBOSE:
        q = np.asarray(rows)
        travel = np.abs(np.diff(q, axis=0)).sum(axis=0)
        print(f"[path] {s[-1] * 1000:.0f} mm, {len(rows)} points: {t_path:.2f} s by speed, {t[-1]:.2f} s with the joints; "
              f"joint travel (deg) {np.round(np.degrees(travel)).astype(int).tolist()}", flush=True)
    v = joint_velocities(rows, t)
    traj = JointTrajectory(joint_names=list(ARM_JOINTS))
    for row, ti, vi in zip(rows[1:], t[1:], v[1:]):
        traj.points.append(JointTrajectoryPoint(positions=[float(x) for x in row], velocities=[float(x) for x in vi],
                                                time_from_start=_duration(float(ti))))
    handle = MoveHandle()
    arm._run_trajectory(handle, traj)
    if not handle.wait(timeout):
        handle.cancel()
        raise RuntimeError("the smooth path did not finish in time")
