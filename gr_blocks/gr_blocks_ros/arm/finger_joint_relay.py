"""finger_joint_relay: republish the Kortex driver's joint states on /joint_states with finger_joint in model units.

Real mode only (gr_blocks.launch.py). joint_state_broadcaster publishes on /joint_state_broadcaster/joint_states
(use_local_topics), where finger_joint is the driver's value (Robotiq percent * 0.81, see gripper.py). This node copies every
message to /joint_states with finger_joint's position replaced by the model angle of the same finger gap, so MoveIt, RViz
and TF place the finger links where the real fingers are. Every other joint, and finger_joint's velocity and effort, are
passed through unchanged.
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from gr_blocks_ros.arm.gripper import driver_to_model

SOURCE = "/joint_state_broadcaster/joint_states"
FINGER = "finger_joint"


class FingerJointRelay(Node):
    def __init__(self):
        super().__init__("finger_joint_relay")
        self._pub = self.create_publisher(JointState, "/joint_states", 10)
        self.create_subscription(JointState, SOURCE, self._relay, 10)

    def _relay(self, msg):
        if FINGER in msg.name:
            i = msg.name.index(FINGER)
            position = list(msg.position)
            position[i] = driver_to_model(position[i])
            msg.position = position
        self._pub.publish(msg)


def main():
    rclpy.init()
    node = FingerJointRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
