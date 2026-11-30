"""The two meanings of the 2F-140's finger_joint, and the conversions between them. No ROS, no Gazebo: imported by the arms
and by finger_joint_relay.

model angle  [rad]: the URDF joint (robotiq_2f_140.xacro, 0 .. 0.7 rad); MoveIt, RViz, TF and Gazebo place the finger links
                    from it (a non-linear four-bar linkage).
driver value [rad]: what the Kortex driver reads and writes as finger_joint: the Robotiq's percent closed * 0.81 / 100
                    (kortex_driver hardware_interface.cpp; 0.81 is the 2F-85's range), 0 = open .. 0.81 = closed.

Each table is ((angle, ...) rising, (gap mm, ...) falling): the gap between the fingers' contact surfaces at that angle.
"""
import numpy as np

# model angle -> gap, measured in the sim (docs/PHASE2_NOTES.md, gripper_gap): pad frame gap minus the 7.5 mm pad thickness
_MODEL_ANGLE = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7)
_MODEL_FRAME_GAP_MM = (134.2, 105.4, 69.1, 50.0, 30.4, 10.6)
_PAD_THICKNESS_MM = 7.5  # pad collision box along its normal (URDF)
MODEL_TABLE = (_MODEL_ANGLE, tuple(g - _PAD_THICKNESS_MM for g in _MODEL_FRAME_GAP_MM))
MODEL_MAX = 0.7  # rad, upper limit of finger_joint in the URDF

# driver value -> gap, measured on the real 2F-140 on 2026-11-25 (docs/REAL_ARM.md, measurement 1): finger_joint as the driver
# reported it on /joint_state_broadcaster/joint_states after commanding 0.0, 0.1, ... 0.7, and the caliper gap between the pads'
# contact faces. Commanding 0.7 stalls at 0.634 with the pads touching: the gripper is closed there, not at 0.81.
DRIVER_TABLE = ((0.0032, 0.0992, 0.1985, 0.2977, 0.3970, 0.4994, 0.5987, 0.6339),
                (140.0, 120.0, 98.0, 75.0, 50.0, 26.0, 2.0, 0.0))


def angle_to_mm(angle, table):
    """Gap [mm] at `angle` by the table (clamped to its ends)."""
    angles, gaps = table
    return float(np.interp(angle, angles, gaps))


def mm_to_angle(mm, table):
    """Angle that gives the gap `mm` by the table (clamped to its ends)."""
    angles, gaps = table
    return float(np.interp(mm, gaps[::-1], angles[::-1]))


def driver_to_model(value):
    """The model angle that has the same finger gap as the driver's `value` (within 0 .. MODEL_MAX)."""
    return min(MODEL_MAX, max(0.0, mm_to_angle(angle_to_mm(value, DRIVER_TABLE), MODEL_TABLE)))
