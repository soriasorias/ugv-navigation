"""
potential_fields.py
===================
Navegador por campos potenciales artificiales para el UGV.

Concepto:
    F_total = F_atractiva(destino) + F_repulsiva(obstáculos)

    F_atractiva  → jala el robot hacia el destino
    F_repulsiva  → empuja el robot lejos de obstáculos cercanos

El resultado es un vector de fuerza 2D que se convierte en
comandos (linear, angular) para el carrito diferencial.

Parámetros clave:
    KA       : ganancia atractiva
    KR       : ganancia repulsiva
    D0       : radio de influencia de obstáculos (metros)
    MIN_DIST : distancia mínima de seguridad antes de frenar

Métricas que registra:
    - pasos totales
    - distancia recorrida
    - distancia mínima a obstáculos
    - resultado: éxito / colisión / timeout
"""

import math
import time
import threading

import rclpy

from ugv_agent_node import make_node, ACTION_DURATION, GOAL_X, GOAL_Y

# ── Parámetros del campo potencial ────────────────────────────────
KA   = 1.2    # ganancia atractiva
KR   = 0.8    # ganancia repulsiva
D0   = 1.0    # radio de influencia de obstáculos (metros)

# ── Parámetros de control ─────────────────────────────────────────
MAX_LINEAR   = 0.3    # m/s máximo
MAX_ANGULAR  = 1.5    # rad/s máximo
MIN_DIST_SAFE = 0.18  # metros — frena si hay obstáculo más cerca
DT           = 0.1    # segundos entre ciclos de control
MAX_STEPS    = 2000   # timeout

# ── Ángulos centrales de cada sector del LiDAR (8 sectores x 45°) ─
# Sector 0 = frente, sentido antihorario
SECTOR_ANGLES = [math.radians(i * 45) for i in range(8)]


def compute_forces(state: dict) -> tuple:
    """
    Calcula la fuerza total del campo potencial.

    Retorna:
        (fx, fy) en el marco del robot
    """
    dist_goal  = state["dist_goal"]
    angle_goal = state["angle_goal"]
    sectors    = state["sectors"]

    # ── Fuerza atractiva ─────────────────────────────────────────
    # Proporcional a la distancia al destino, apunta hacia él
    fa_x = KA * dist_goal * math.cos(angle_goal)
    fa_y = KA * dist_goal * math.sin(angle_goal)

    # ── Fuerza repulsiva ─────────────────────────────────────────
    # Suma de contribuciones de cada sector del LiDAR
    fr_x = 0.0
    fr_y = 0.0

    for i, (dist, angle) in enumerate(zip(sectors, SECTOR_ANGLES)):
        if dist > D0 or math.isinf(dist):
            continue  # fuera del radio de influencia

        # Magnitud: crece cuanto más cerca está el obstáculo
        magnitude = KR * (1.0/dist - 1.0/D0) * (1.0 / (dist**2))

        # Dirección: opuesta al obstáculo (empuja hacia afuera)
        fr_x -= magnitude * math.cos(angle)
        fr_y -= magnitude * math.sin(angle)

    # ── Fuerza total ──────────────────────────────────────────────
    fx = fa_x + fr_x
    fy = fa_y + fr_y

    return fx, fy


def forces_to_cmd(fx: float, fy: float) -> tuple:
    """
    Convierte el vector de fuerza en comandos (linear, angular)
    para un robot diferencial.

    La componente fx determina la velocidad lineal (adelante/atrás).
    La componente fy determina la velocidad angular (giro).
    """
    # Velocidad lineal: proyección sobre el eje frontal del robot
    linear = max(-MAX_LINEAR, min(MAX_LINEAR, fx))

    # Velocidad angular: proporcional a la desviación lateral
    # Si hay fuerza lateral, el robot gira para alinearse
    angular = max(-MAX_ANGULAR, min(MAX_ANGULAR, fy))

    # Si el robot está girando mucho, reduce velocidad lineal
    if abs(angular) > 0.8:
        linear *= 0.5

    return linear, angular


def run_episode(node, executor, verbose=True) -> dict:
    """
    Ejecuta un episodio completo de navegación por campos potenciales.

    Retorna dict con métricas del episodio.
    """
    step          = 0
    dist_min      = float("inf")
    dist_traveled = 0.0
    prev_x = prev_y = None
    t_start = time.time()

    while step < MAX_STEPS:
        # Spin para recibir mensajes
        executor.spin_once(timeout_sec=DT)

        state = node.get_state()
        if not state:
            continue

        x, y = state["x"], state["y"]

        # Distancia recorrida acumulada
        if prev_x is not None:
            dist_traveled += math.sqrt((x-prev_x)**2 + (y-prev_y)**2)
        prev_x, prev_y = x, y

        # Distancia mínima a obstáculos
        if state["min_dist"] < dist_min:
            dist_min = state["min_dist"]

        # ── Verificar condiciones de término ──────────────────────
        if state["reached"]:
            node.stop()
            result = "exito"
            break

        if state["collision"] or state["min_dist"] < MIN_DIST_SAFE:
            node.stop()
            result = "colision"
            break

        # ── Calcular y aplicar campo potencial ────────────────────
        fx, fy = compute_forces(state)
        linear, angular = forces_to_cmd(fx, fy)

        # Publicar comando directo (no acción discreta)
        from geometry_msgs.msg import Twist
        cmd = Twist()
        cmd.linear.x  = linear
        cmd.angular.z = angular
        node._cmd_pub.publish(cmd)

        if verbose and step % 50 == 0:
            print(f"  paso {step:4d} | "
                  f"pos ({x:6.2f},{y:6.2f}) | "
                  f"dist_goal {state['dist_goal']:.2f}m | "
                  f"min_obs {state['min_dist']:.2f}m | "
                  f"cmd ({linear:.2f}, {angular:.2f})")

        step += 1

    else:
        node.stop()
        result = "timeout"

    elapsed = time.time() - t_start

    metrics = {
        "resultado":      result,
        "pasos":          step,
        "tiempo_s":       round(elapsed, 1),
        "dist_traveled":  round(dist_traveled, 2),
        "dist_min_obs":   round(dist_min, 3),
        "dist_final":     round(state["dist_goal"], 2),
    }

    return metrics


def main():
    node, executor = make_node()

    print("Esperando sensores...", end="", flush=True)
    while not node.ready():
        executor.spin_once(timeout_sec=0.1)
        print(".", end="", flush=True)
    print(" listo!\n")

    print(f"Destino: ({GOAL_X}, {GOAL_Y})")
    print(f"KA={KA}  KR={KR}  D0={D0}m\n")
    print("─" * 60)

    metrics = run_episode(node, executor, verbose=True)

    print("\n─" * 60)
    print("=== Resultado del episodio ===")
    for k, v in metrics.items():
        print(f"  {k:<20}: {v}")

    rclpy.shutdown()


if __name__ == "__main__":
    main()
