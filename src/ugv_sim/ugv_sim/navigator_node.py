"""
navigator_node.py
=================
Nodo integrado: planner + Pure Pursuit + ROS 2.
"""

import math
import time
import sys

import rclpy
import rclpy.time
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan

from tf2_ros import Buffer, TransformListener, LookupException, ExtrapolationException
from rclpy.duration import Duration

sys.path.insert(0, "/home/soria/ros2_ws/src/ugv_sim/ugv_sim")
from planner_potential import (
    cluster_scan, plan_trajectory, needs_replan, SAME_OBS_TOL,
)
from pure_pursuit import pure_pursuit_step, STOP_DIST

GOAL_X     =  0.0
GOAL_Y     =  0.0
CTRL_HZ    = 10.0
EMERGENCY_DIST = 0.18

REPLAN_COOLDOWN = 1.5   # segundos mínimos entre replanificaciones


class NavigatorNode(Node):

    def __init__(self):
        super().__init__("navigator")

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self._odom = None
        self._scan = None
        self._trajectory     = []
        self._known_obstacles = []
        self._traj_idx       = 0
        self._t_last_replan  = 0.0

        self._step_count   = 0
        self._dist_total   = 0.0
        self._dist_min_obs = float("inf")
        self._prev_pos     = None
        self._t_start      = None
        self._result       = None
        self._replans      = 0

        self.create_subscription(Odometry,  "/odom", self._odom_cb, qos)
        self.create_subscription(LaserScan, "/scan", self._scan_cb, qos)
        # TF buffer para leer la pose en frame 'map'
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._cmd_pub  = self.create_publisher(Twist, "/cmd_vel", 10)
        self._path_pub = self.create_publisher(Path,  "/planned_path", 10)

        self._timer = self.create_timer(1.0 / CTRL_HZ, self._control_step)
        self.get_logger().info(f"NavigatorNode iniciado — destino ({GOAL_X}, {GOAL_Y})")

    def _odom_cb(self, msg): self._odom = msg
    def _scan_cb(self, msg): self._scan = msg

    def _quat_to_yaw(self, q):
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def _get_pose(self):
        """
        Lee la pose del robot en frame 'map' (corregida por SLAM).
        Si SLAM aún no publica el TF, retorna None.
        """
        try:
            t = self._tf_buffer.lookup_transform(
                "map", "base_link",
                rclpy.time.Time(),
                timeout=Duration(seconds=0.1)
            )
            x = t.transform.translation.x
            y = t.transform.translation.y
            q = t.transform.rotation
            return x, y, self._quat_to_yaw(q)
        except Exception:
            # TF no listo aún (map -> base_link puede no estar conectado al inicio)
            return None

    def _get_obstacles(self, robot_x, robot_y, robot_theta):
        if self._scan is None:
            return []
        return cluster_scan(
            list(self._scan.ranges),
            self._scan.angle_min,
            self._scan.angle_increment,
            robot_x, robot_y, robot_theta,
        )

    def _merge_obstacles(self, known, new):
        """
        Combina obstáculos conocidos con nuevos.
        Si un nuevo está cerca de uno conocido, lo descarta (es el mismo).
        Si es realmente nuevo, lo agrega.
        """
        merged = list(known)
        for ox, oy in new:
            duplicate = False
            for kx, ky in known:
                if math.hypot(ox - kx, oy - ky) < SAME_OBS_TOL:
                    duplicate = True
                    break
            if not duplicate:
                merged.append((ox, oy))
        return merged

    def _prune_obstacles(self, obstacles, robot_pos):
        """Descarta obstáculos lejanos (>3m) para evitar acumulación infinita."""
        rx, ry = robot_pos
        return [(ox, oy) for (ox, oy) in obstacles
                if math.hypot(ox - rx, oy - ry) < 3.0]

    def _publish_path(self):
        if not self._trajectory:
            return
        path = Path()
        path.header.stamp    = self.get_clock().now().to_msg()
        path.header.frame_id = "map"
        for (x, y) in self._trajectory:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self._path_pub.publish(path)

    def _stop(self):
        self._cmd_pub.publish(Twist())

    def _control_step(self):
        if self._result is not None:
            return

        pose = self._get_pose()
        if pose is None or self._scan is None:
            return
        x, y, theta = pose

        if self._t_start is None:
            self._t_start = time.time()

        if self._prev_pos is not None:
            self._dist_total += math.hypot(x - self._prev_pos[0], y - self._prev_pos[1])
        self._prev_pos = (x, y)
        self._step_count += 1

        obstacles = self._get_obstacles(x, y, theta)

        min_d = float("inf")
        for r in self._scan.ranges:
            if not math.isnan(r) and not math.isinf(r) and r > 0:
                if r < min_d:
                    min_d = r
        if min_d < self._dist_min_obs:
            self._dist_min_obs = min_d

        if min_d < EMERGENCY_DIST:
            self._stop()
            self._result = "colision"
            self._report()
            return

        dist_goal = math.hypot(GOAL_X - x, GOAL_Y - y)
        if dist_goal < STOP_DIST:
            self._stop()
            self._result = "exito"
            self._report()
            return

        # ── Replanificación con cooldown ──────────────────────────
        now = time.time()
        can_replan = (now - self._t_last_replan) > REPLAN_COOLDOWN

        replan = False
        reason = ""
        if not self._trajectory:
            replan = True
            reason = "inicial"
        elif can_replan and needs_replan(
                self._trajectory, obstacles, self._known_obstacles, (x, y)):
            replan = True
            reason = "obstaculo_nuevo"

        if replan:
            # Acumular el conocimiento — no resetear
            self._known_obstacles = self._merge_obstacles(
                self._known_obstacles, obstacles)
            self._trajectory = plan_trajectory(
                (x, y), (GOAL_X, GOAL_Y), self._known_obstacles)
            self._traj_idx = 0
            self._t_last_replan = now
            self._replans += 1
            self.get_logger().info(
                f"Replan #{self._replans} ({reason}): "
                f"{len(self._trajectory)} pts | "
                f"obs_total: {len(self._known_obstacles)} | "
                f"obs_scan: {len(obstacles)}"
            )
            self._publish_path()

        if not self._trajectory:
            self._stop()
            return

        v, omega, self._traj_idx = pure_pursuit_step(
            (x, y), theta, self._trajectory, self._traj_idx)

        cmd = Twist()
        cmd.linear.x  = float(v)
        cmd.angular.z = float(omega)
        self._cmd_pub.publish(cmd)

        if self._step_count % 30 == 0:
            self.get_logger().info(
                f"step {self._step_count:4d} | "
                f"pos ({x:5.2f},{y:5.2f}) | "
                f"goal_d {dist_goal:.2f}m | "
                f"min_obs {min_d:.2f}m | "
                f"v {v:.2f} ω {omega:.2f}"
            )

    def _report(self):
        elapsed = time.time() - self._t_start if self._t_start else 0
        print("\n" + "═" * 60)
        print("  RESULTADO")
        print("═" * 60)
        print(f"  resultado    : {self._result}")
        print(f"  pasos        : {self._step_count}")
        print(f"  tiempo       : {elapsed:.1f}s")
        print(f"  distancia    : {self._dist_total:.2f}m")
        print(f"  replans      : {self._replans}")
        print(f"  min obs      : {self._dist_min_obs:.3f}m")
        d_optima = math.hypot(GOAL_X - (-3.0), GOAL_Y - (-3.0))
        if self._dist_total > 0:
            print(f"  eficiencia   : {d_optima/self._dist_total:.2%}")
        print("═" * 60 + "\n")


def main():
    rclpy.init()
    node = NavigatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node._stop()
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
