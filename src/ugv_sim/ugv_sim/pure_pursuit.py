"""
pure_pursuit.py
===============
Controlador Pure Pursuit para seguimiento de trayectorias.

Idea:
    1. Encuentra en la trayectoria el punto a distancia L del robot
       (lookahead). L es adaptativo: L = k_v * v + L_min
    2. Calcula el ángulo α entre el heading del robot y ese punto
    3. ω = 2·v·sin(α) / L

Frenado al destino:
    Cuando la distancia al último punto de la trayectoria es menor
    que BRAKE_DIST, se reduce v linealmente hasta cero.
"""

import math
from typing import List, Tuple, Optional

Point = Tuple[float, float]

# ── Parámetros del controlador ────────────────────────────────────
V_NOMINAL    = 0.25      # m/s — velocidad de crucero
V_MIN        = 0.05      # m/s — velocidad mínima en curvas cerradas
MAX_ANGULAR  = 1.5       # rad/s — saturación de ω

# Lookahead adaptativo: L = K_LOOKAHEAD * v + L_MIN
K_LOOKAHEAD  = 1.5       # segundos de horizonte
L_MIN        = 0.25      # metros — lookahead mínimo cuando v≈0

# Frenado suave cerca del destino
BRAKE_DIST   = 0.50      # m — empieza a frenar a esta distancia
STOP_DIST    = 0.15      # m — frena por completo

# Reducción de v en curvas cerradas (|α| grande)
ALPHA_SLOW   = math.radians(45)  # umbral para reducir velocidad


def find_lookahead_point(trajectory: List[Point],
                         robot_pos: Point,
                         lookahead: float,
                         start_idx: int = 0) -> Tuple[Optional[Point], int]:
    """
    Encuentra el primer punto de la trayectoria que está a distancia
    >= lookahead del robot, empezando a buscar desde start_idx.

    Si todos los puntos están más cerca que lookahead, retorna el
    último punto (significa que estamos cerca del final).

    Retorna (punto, índice). El índice se usa en la siguiente llamada
    como start_idx para no buscar desde el principio (optimización
    cuando la trayectoria es larga).
    """
    if not trajectory:
        return None, 0

    rx, ry = robot_pos

    # 1) Encontrar el punto más cercano al robot (desde start_idx)
    min_dist = float("inf")
    nearest_idx = start_idx
    for i in range(start_idx, len(trajectory)):
        tx, ty = trajectory[i]
        d = math.hypot(tx - rx, ty - ry)
        if d < min_dist:
            min_dist = d
            nearest_idx = i

    # 2) Avanzar desde el más cercano hasta encontrar uno a >= lookahead
    for i in range(nearest_idx, len(trajectory)):
        tx, ty = trajectory[i]
        d = math.hypot(tx - rx, ty - ry)
        if d >= lookahead:
            return (tx, ty), i

    # 3) Si no se encontró, devolver el último punto
    return trajectory[-1], len(trajectory) - 1


def pure_pursuit_step(robot_pos: Point,
                      robot_theta: float,
                      trajectory: List[Point],
                      last_idx: int = 0,
                      v_nominal: float = V_NOMINAL) -> Tuple[float, float, int]:
    """
    Calcula un comando (v, ω) para seguir la trayectoria.

    Args:
        robot_pos    : (x, y) del robot en el mapa
        robot_theta  : orientación del robot (radianes)
        trajectory   : lista de puntos de la curva a seguir
        last_idx     : último índice usado (para no buscar desde 0)
        v_nominal    : velocidad deseada de crucero

    Returns:
        (v, omega, new_idx)
    """
    if not trajectory:
        return 0.0, 0.0, 0

    # ── 1) Distancia al destino final ────────────────────────────
    goal = trajectory[-1]
    dist_to_goal = math.hypot(goal[0] - robot_pos[0],
                              goal[1] - robot_pos[1])

    # Frenado al destino
    if dist_to_goal < STOP_DIST:
        return 0.0, 0.0, last_idx

    if dist_to_goal < BRAKE_DIST:
        # Interpolación lineal de v entre STOP_DIST y BRAKE_DIST
        v = v_nominal * (dist_to_goal - STOP_DIST) / (BRAKE_DIST - STOP_DIST)
        v = max(V_MIN, v)
    else:
        v = v_nominal

    # ── 2) Calcular lookahead adaptativo ─────────────────────────
    lookahead = K_LOOKAHEAD * v + L_MIN

    # ── 3) Encontrar el punto objetivo ───────────────────────────
    target, idx = find_lookahead_point(trajectory, robot_pos,
                                       lookahead, last_idx)
    if target is None:
        return 0.0, 0.0, last_idx

    # ── 4) Ángulo entre heading del robot y vector al target ─────
    dx = target[0] - robot_pos[0]
    dy = target[1] - robot_pos[1]
    angle_to_target = math.atan2(dy, dx)

    # alpha = error de orientación, normalizado a [-pi, pi]
    alpha = angle_to_target - robot_theta
    alpha = math.atan2(math.sin(alpha), math.cos(alpha))

    # ── 5) Reducir v en curvas cerradas ──────────────────────────
    if abs(alpha) > ALPHA_SLOW:
        # interpola entre v y V_MIN según qué tan grande es alpha
        factor = max(0.0, 1.0 - (abs(alpha) - ALPHA_SLOW) / (math.pi - ALPHA_SLOW))
        v = max(V_MIN, v * factor)

        # recalcular lookahead con v actualizada
        lookahead = K_LOOKAHEAD * v + L_MIN

    # ── 6) Ley de Pure Pursuit ───────────────────────────────────
    # ω = 2·v·sin(α) / L
    if lookahead < 1e-3:
        omega = 0.0
    else:
        omega = 2.0 * v * math.sin(alpha) / lookahead

    # Saturación
    omega = max(-MAX_ANGULAR, min(MAX_ANGULAR, omega))

    return v, omega, idx


# ──────────────────────────────────────────────────────────────────
# Test: simula un robot puntual siguiendo una trayectoria sintética
# ──────────────────────────────────────────────────────────────────

def main():
    """Test offline: simula seguimiento de una curva sinusoidal."""
    import numpy as np

    # Trayectoria sintética: curva sinusoidal
    ts = np.linspace(0, 6, 120)
    trajectory = [(t, math.sin(t) * 1.5) for t in ts]

    # Estado del robot simulado
    x, y, theta = 0.0, 0.5, 0.0   # arranca un poco desviado
    dt = 0.05
    history_x, history_y = [x], [y]
    last_idx = 0
    steps = 0

    while True:
        v, omega, last_idx = pure_pursuit_step(
            (x, y), theta, trajectory, last_idx)

        if v < 1e-3 and omega < 1e-3:
            break

        # Modelo cinemático diferencial
        x     += v * math.cos(theta) * dt
        y     += v * math.sin(theta) * dt
        theta += omega * dt

        history_x.append(x)
        history_y.append(y)
        steps += 1

        if steps > 1500:
            break

    print(f"Simulación: {steps} pasos")
    print(f"Posición final: ({x:.2f}, {y:.2f})")
    print(f"Destino:        ({trajectory[-1][0]:.2f}, {trajectory[-1][1]:.2f})")
    err = math.hypot(x - trajectory[-1][0], y - trajectory[-1][1])
    print(f"Error final:    {err:.3f}m")

    # Plot
    try:
        import matplotlib.pyplot as plt

        tx = [p[0] for p in trajectory]
        ty = [p[1] for p in trajectory]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(tx, ty, "b--", label="Trayectoria deseada", linewidth=2)
        ax.plot(history_x, history_y, "r-", label="Robot", linewidth=2)
        ax.plot(history_x[0], history_y[0], "go", markersize=12, label="Inicio")
        ax.plot(trajectory[-1][0], trajectory[-1][1], "k*", markersize=18, label="Destino")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title(f"Pure Pursuit — V_NOM={V_NOMINAL}, K_LH={K_LOOKAHEAD}")
        plt.savefig("/tmp/pursuit_test.png", dpi=80, bbox_inches="tight")
        print("[Imagen guardada en /tmp/pursuit_test.png]")
        plt.show()

    except ImportError:
        print("(matplotlib no disponible)")


if __name__ == "__main__":
    main()
