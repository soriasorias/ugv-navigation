"""
planner_potential.py
====================
Planner por campos potenciales con componente tangencial.
"""

import math
from typing import List, Tuple

# ── Parámetros del campo ──────────────────────────────────────────
KA       = 1.0
KR       = 0.5
ALPHA    = 1.0
D0       = 0.9

# ── Integración ───────────────────────────────────────────────────
STEP_SIZE = 0.05
MAX_STEPS = 500
GOAL_TOL  = 0.20

# ── Clustering LiDAR ──────────────────────────────────────────────
CLUSTER_GAP = 0.25
MIN_RANGE   = 0.15
MAX_RANGE   = 4.5

# ── Replanificación ───────────────────────────────────────────────
SAME_OBS_TOL    = 0.40   # m: dos detecciones se consideran el mismo obstáculo
TRAJ_PROX_TOL   = 0.50   # m: obstáculo nuevo "cerca" de la trayectoria
LOOKAHEAD_REPLAN = 2.0   # m: solo mira obstáculos en este radio adelante

Point = Tuple[float, float]


# Offset del LiDAR respecto al base_link (en el marco del robot)
LIDAR_OFFSET_X = 0.12  # metros — el LiDAR está adelante del centro
LIDAR_OFFSET_Y = 0.0

def cluster_scan(ranges, angle_min, angle_increment,
                 robot_x, robot_y, robot_theta):
    # Calcular la posición del LiDAR en el marco del mapa
    lidar_x = robot_x + LIDAR_OFFSET_X * math.cos(robot_theta) \
                      - LIDAR_OFFSET_Y * math.sin(robot_theta)
    lidar_y = robot_y + LIDAR_OFFSET_X * math.sin(robot_theta) \
                      + LIDAR_OFFSET_Y * math.cos(robot_theta)

    points_map = []
    for i, r in enumerate(ranges):
        if math.isnan(r) or math.isinf(r):
            continue
        if r < MIN_RANGE or r > MAX_RANGE:
            continue
        angle_local = angle_min + i * angle_increment
        angle_world = robot_theta + angle_local
        # Proyectar desde la posición real del LiDAR, no del base_link
        x = lidar_x + r * math.cos(angle_world)
        y = lidar_y + r * math.sin(angle_world)
        points_map.append((x, y))

    if not points_map:
        return []

    clusters = [[points_map[0]]]
    for p in points_map[1:]:
        last = clusters[-1][-1]
        if math.hypot(p[0] - last[0], p[1] - last[1]) < CLUSTER_GAP:
            clusters[-1].append(p)
        else:
            clusters.append([p])

    return [(sum(p[0] for p in c)/len(c),
             sum(p[1] for p in c)/len(c)) for c in clusters]


def force_at(x, y, goal, obstacles):
    dx_goal = goal[0] - x
    dy_goal = goal[1] - y
    d_goal  = math.hypot(dx_goal, dy_goal)

    if d_goal < 1e-3:
        return 0.0, 0.0

    fa_x = KA * dx_goal / d_goal
    fa_y = KA * dy_goal / d_goal

    fr_x = fr_y = 0.0
    for ox, oy in obstacles:
        dx = x - ox
        dy = y - oy
        d  = math.hypot(dx, dy)
        if d > D0 or d < 1e-3:
            continue

        mag_rad = KR * (1.0/(d*d) - 1.0/(D0*d))
        rad_x = dx / d
        rad_y = dy / d

        perp1 = (-rad_y,  rad_x)
        perp2 = ( rad_y, -rad_x)
        gdx = dx_goal / d_goal
        gdy = dy_goal / d_goal
        dot1 = perp1[0]*gdx + perp1[1]*gdy
        dot2 = perp2[0]*gdx + perp2[1]*gdy
        perp = perp1 if dot1 > dot2 else perp2

        fr_x += mag_rad * rad_x
        fr_y += mag_rad * rad_y
        fr_x += ALPHA * mag_rad * perp[0]
        fr_y += ALPHA * mag_rad * perp[1]

    return fa_x + fr_x, fa_y + fr_y


def plan_trajectory(start, goal, obstacles):
    trajectory = [start]
    x, y = start

    for _ in range(MAX_STEPS):
        if math.hypot(goal[0] - x, goal[1] - y) < GOAL_TOL:
            trajectory.append(goal)
            break

        fx, fy = force_at(x, y, goal, obstacles)
        mag = math.hypot(fx, fy)
        if mag < 1e-4:
            break

        x += STEP_SIZE * fx / mag
        y += STEP_SIZE * fy / mag
        trajectory.append((x, y))

    return trajectory


def needs_replan(trajectory, obstacles, known_obstacles, robot_pos):
    """
    Versión mejorada:
    - Tolerancia mayor para 'mismo obstáculo' (SAME_OBS_TOL)
    - Solo mira obstáculos cerca del robot (LOOKAHEAD_REPLAN)
    - Solo mira segmentos de la trayectoria por delante del robot
    """
    rx, ry = robot_pos

    # Filtrar obstáculos: solo los que están dentro del horizonte
    nearby_obstacles = [
        (ox, oy) for (ox, oy) in obstacles
        if math.hypot(ox - rx, oy - ry) < LOOKAHEAD_REPLAN
    ]

    # Identificar obstáculos verdaderamente nuevos
    new_obstacles = []
    for ox, oy in nearby_obstacles:
        is_new = True
        for kx, ky in known_obstacles:
            if math.hypot(ox - kx, oy - ky) < SAME_OBS_TOL:
                is_new = False
                break
        if is_new:
            new_obstacles.append((ox, oy))

    if not new_obstacles:
        return False

    # Encontrar el punto de la trayectoria más cercano al robot
    min_dist = float("inf")
    idx_near = 0
    for i, (tx, ty) in enumerate(trajectory):
        d = math.hypot(tx - rx, ty - ry)
        if d < min_dist:
            min_dist = d
            idx_near = i

    # Solo mira la trayectoria por delante del robot
    for tx, ty in trajectory[idx_near:]:
        # Y solo puntos dentro del horizonte de replanificación
        if math.hypot(tx - rx, ty - ry) > LOOKAHEAD_REPLAN:
            break
        for ox, oy in new_obstacles:
            if math.hypot(ox - tx, oy - ty) < TRAJ_PROX_TOL:
                return True

    return False


def main():
    """Test offline."""
    start = (-3.0, -3.0)
    goal  = ( 3.0,  3.0)
    obstacles = [(0.0, 0.0), (1.5, -1.0), (-1.5, 1.0),
                 (-1.0, -2.0), (1.0, 2.0)]

    traj = plan_trajectory(start, goal, obstacles)
    print(f"Trayectoria: {len(traj)} puntos")
    print(f"Último: ({traj[-1][0]:.2f}, {traj[-1][1]:.2f})")
    print(f"Distancia al goal: {math.hypot(traj[-1][0]-goal[0], traj[-1][1]-goal[1]):.3f}m")


if __name__ == "__main__":
    main()
