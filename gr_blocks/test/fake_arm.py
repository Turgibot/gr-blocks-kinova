"""A fake GrArm for tests without ROS: records every call; every move succeeds at once. ee_pose() is the last commanded
end-effector pose (start: OBSERVE)."""
import numpy as np

OBSERVE = (np.array([0.45, 0.0, 0.35]), (0.0, 0.7071068, 0.0, 0.7071068))


def _r(v):
    """Rounded plain values, so traces compare exactly across float noise below 1e-9."""
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, (int, float, np.floating, np.integer)):
        return round(float(v), 9)
    return [_r(x) for x in v]


class _Done:
    def wait(self, timeout=None):
        return True

    def cancel(self):
        pass

    def done(self):
        return True


class FakeArm:
    def __init__(self):
        self.calls = []
        self._pose = (OBSERVE[0].copy(), OBSERVE[1])
        self.held = None

    def log(self, call, **kwargs):
        self.calls.append([call, {k: _r(v) for k, v in sorted(kwargs.items())}])

    def move_gripper_dist(self, mm, duration=1.0):
        self.log("gripper", mm=mm, duration=duration)
        return _Done()

    def move_fk(self, angles, duration=3.0, collision=None):
        self.log("fk", angles=angles, duration=duration)
        self._pose = (OBSERVE[0].copy(), OBSERVE[1])
        return _Done()

    def move_ik(self, position, orientation=None, duration=3.0, collision=None, target=None, pointing=None, align=None,
                roll=0.0, straight=False):
        self.log("ik", position=position, orientation=orientation, duration=duration, collision=collision, target=target,
                 pointing=pointing, align=align, roll=roll, straight=straight)
        self._pose = (np.asarray(position, float).copy(), orientation if orientation is not None else self._pose[1])
        return _Done()

    def ee_pose(self):
        return self._pose[0].copy(), self._pose[1]

    def grasp(self, cube):
        self.log("grasp", cube=cube)
        self.held = cube

    def release(self, cube, open_mm, duration):
        self.log("release", cube=cube, open_mm=open_mm, duration=duration)
        self.held = None

    def add_collision_boxes(self, boxes):
        self.log("boxes", boxes=[[b[0], *[_r(x) for x in b[1:]]] for b in boxes])

    def planning_scene_objects(self):
        return self.scene_world, self.scene_attached

    scene_world, scene_attached = [], []

    def remove_collision_objects(self, names):
        self.log("remove", names=list(names))

    def attach_box(self, name, size, center, yaw, link, touch_links):
        self.log("attach", name=name, size=size, center=center, yaw=yaw, link=link)

    def detach_box(self, name, link, size=None, center=None, yaw=0.0):
        self.log("detach", name=name, size=size, center=center, yaw=yaw, link=link)

    def reset_cubes(self, cubes):
        self.log("reset", cubes=[[c[0], _r(c[1])] for c in cubes])

    def recover(self):
        self.log("recover")
