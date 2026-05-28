"""
ugv_agent_node.py
=================
Nodo ROS 2 que actúa como interfaz entre Gazebo y el pipeline de razonamiento.

Suscribe:
    /odom   → posición y orientación del carrito
    /scan   → lecturas del LiDAR 2D (360 rayos)

Publica:
    /cmd_vel → velocidad lineal y angular

Expone:
    get_state()   → dict con el estado completo listo para tokenizar
    send_action() → ejecuta una acción discreta (0-3)
    reset()       → teletransporta el carrito al spawn

Acciones discretas:
    0 = adelante
    1 = girar izquierda
    2 = girar derecha
    3 = frenar
"""

import math
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

# ── Configuración del entorno ──────────────────────────────────────
GOAL_X      =  3.0
GOAL_Y      =  3.0
SPAWN_X     = -3.0
SPAWN_Y     = -3.0
GOAL_RADIUS =  0.30   # distancia para considerar que llegó

# ── Acciones discretas ─────────────────────────────────────────────
LINEAR_VEL  = 0.3    # m/s al ir adelante
ANGULAR_VEL = 0.8    # rad/s al girar
ACTION_DURATION = 0.3  # segundos por acción

ACTIONS = {
    0: ( LINEAR_VEL,  0.0),          # adelante
    1: ( 0.0,         ANGULAR_VEL),  # girar izquierda
    2: ( 0.0,        -ANGULAR_VEL),  # girar derecha
    3: ( 0.0,         0.0),          # frenar
}
ACTION_NAMES = {0: "adelante", 1: "izq", 2: "der", 3: "frenar"}

# ── LiDAR: sectores para el estado compacto ────────────────────────
# 8 sectores de 45° cada uno, empezando en frente
N_SECTORS = 8


class UGVAgentNode(Node):

    def __init__(self):
        super().__init__("ugv_agent")

        # QoS compatible con Gazebo bridge
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # ── Estado interno ─────────────────────────────────────────
        self._lock    = threading.Lock()
        self._odom    = None   # último mensaje /odom
        self._scan    = None   # último mensaje /scan

        # ── Suscriptores ───────────────────────────────────────────
        self.create_subscription(Odometry,  "/odom", self._odom_cb, qos)
        self.create_subscription(LaserScan, "/scan", self._scan_cb, qos)

        # ── Publicador ────────────────────────────────────────────
        self._cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        self.get_logger().info("UGVAgentNode iniciado — esperando sensores...")

    # ── Callbacks ─────────────────────────────────────────────────

    def _odom_cb(self, msg: Odometry):
        with self._lock:
            self._odom = msg

    def _scan_cb(self, msg: LaserScan):
        with self._lock:
            self._scan = msg

    # ── API pública ───────────────────────────────────────────────

    def ready(self) -> bool:
        """True cuando ya llegaron al menos un odom y un scan."""
        with self._lock:
            return self._odom is not None and self._scan is not None

    def get_state(self) -> dict:
        """
        Devuelve el estado completo del agente.

        Campos:
            x, y        : posición en el mapa (metros)
            theta       : orientación (radianes, [-pi, pi])
            vx, vy      : velocidad lineal x/y
            omega       : velocidad angular
            dist_goal   : distancia euclidiana al destino
            angle_goal  : ángulo relativo al destino (radianes)
            sectors     : lista de N_SECTORS distancias mínimas por sector (metros)
            min_dist    : distancia mínima al obstáculo más cercano
            reached     : True si llegó al destino
            collision   : True si hay obstáculo a menos de 0.15m
        """
        with self._lock:
            odom  = self._odom
            scan  = self._scan

        if odom is None or scan is None:
            return {}

        # Posición y orientación
        x = odom.pose.pose.position.x
        y = odom.pose.pose.position.y
        q = odom.pose.pose.orientation
        theta = self._quat_to_yaw(q.x, q.y, q.z, q.w)

        # Velocidades
        vx    = odom.twist.twist.linear.x
        vy    = odom.twist.twist.linear.y
        omega = odom.twist.twist.angular.z

        # Relación con el destino
        dx         = GOAL_X - x
        dy         = GOAL_Y - y
        dist_goal  = math.sqrt(dx*dx + dy*dy)
        angle_goal = math.atan2(dy, dx) - theta
        angle_goal = math.atan2(math.sin(angle_goal), math.cos(angle_goal))  # [-pi, pi]

        # Procesar LiDAR
        ranges   = list(scan.ranges)
        n_rays   = len(ranges)
        sectors  = self._compute_sectors(ranges, n_rays)
        min_dist = min(r for r in ranges if not math.isnan(r) and not math.isinf(r)) \
                   if ranges else float("inf")

        return {
            "x":          x,
            "y":          y,
            "theta":      theta,
            "vx":         vx,
            "vy":         vy,
            "omega":      omega,
            "dist_goal":  dist_goal,
            "angle_goal": angle_goal,
            "sectors":    sectors,
            "min_dist":   min_dist,
            "reached":    dist_goal < GOAL_RADIUS,
            "collision":  min_dist < 0.15,
        }

    def send_action(self, action: int):
        """
        Ejecuta una acción discreta durante ACTION_DURATION segundos,
        luego frena.
        """
        if action not in ACTIONS:
            self.get_logger().warn(f"Acción inválida: {action}")
            return

        linear, angular = ACTIONS[action]
        msg = Twist()
        msg.linear.x  = linear
        msg.angular.z = angular
        self._cmd_pub.publish(msg)

    def stop(self):
        """Frena el carrito inmediatamente."""
        self._cmd_pub.publish(Twist())

    # ── Helpers ───────────────────────────────────────────────────

    def _quat_to_yaw(self, x, y, z, w) -> float:
        """Convierte cuaternión a ángulo yaw (rotación en Z)."""
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)

    def _compute_sectors(self, ranges, n_rays) -> list:
        """
        Divide los rayos del LiDAR en N_SECTORS sectores angulares.
        Devuelve la distancia mínima de cada sector.
        El sector 0 corresponde al frente del robot.
        """
        sector_size = n_rays // N_SECTORS
        sectors = []
        for i in range(N_SECTORS):
            start = i * sector_size
            end   = start + sector_size
            rays  = [r for r in ranges[start:end]
                     if not math.isnan(r) and not math.isinf(r) and r > 0]
            sectors.append(min(rays) if rays else float("inf"))
        return sectors


# ── Función de conveniencia para usar el nodo desde scripts ───────

def make_node():
    """
    Inicializa rclpy y devuelve el nodo listo para usar.
    Usar en scripts externos:

        node, executor = make_node()
        while not node.ready():
            executor.spin_once(timeout_sec=0.1)
        state = node.get_state()
    """
    rclpy.init()
    node     = UGVAgentNode()
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    return node, executor


# ── Main: modo de prueba ──────────────────────────────────────────

def main():
    node, executor = make_node()

    print("Esperando sensores...", end="", flush=True)
    while not node.ready():
        executor.spin_once(timeout_sec=0.1)
        print(".", end="", flush=True)
    print(" listo!\n")

    print("=== Test de acciones ===")
    for action in [0, 1, 2, 3]:
        state = node.get_state()
        print(f"\nAcción: {ACTION_NAMES[action]}")
        print(f"  Pos:       ({state['x']:.2f}, {state['y']:.2f})")
        print(f"  Theta:     {math.degrees(state['theta']):.1f}°")
        print(f"  Dist goal: {state['dist_goal']:.2f}m")
        print(f"  Min dist:  {state['min_dist']:.2f}m")
        print(f"  Sectores:  {[f'{s:.2f}' for s in state['sectors']]}")
        print(f"  Reached:   {state['reached']}")
        print(f"  Collision: {state['collision']}")

        node.send_action(action)
        for _ in range(int(ACTION_DURATION / 0.05)):
            executor.spin_once(timeout_sec=0.05)

        node.stop()
        executor.spin_once(timeout_sec=0.2)

    print("\n=== Test completado ===")
    node.stop()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
