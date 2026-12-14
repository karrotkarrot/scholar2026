"""2D raycast classroom simulator with free-order multi-hoop visual navigation.

Matches the 3-pathway visual perception pipeline:
  1. Grayscale striped walls -> T4/T5 Optical Flow & LPLC2 Looming
  2. Color-masked visible hoops (Winner-Take-All largest contour) -> TuBu/FC2 alignment
  3. Any uncooled hoop in view can be passed in either direction for rapid dopamine rewards
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

Segment = tuple[float, float, float, float]


@dataclass
class Hoop:
    """A passable 2D hoop/gate defined by center, unit orientation normal, and opening width."""

    cx: float
    cy: float
    nx: float
    ny: float
    width: float = 1.0

    def endpoints(self) -> tuple[float, float, float, float]:
        """Return (x1, y1, x2, y2) of the hoop opening segment perpendicular to normal."""
        tx, ty = -self.ny, self.nx
        hw = self.width * 0.5
        return (self.cx - tx * hw, self.cy - ty * hw, self.cx + tx * hw, self.cy + ty * hw)


@dataclass
class VisualObservation:
    """Camera observation matching the Ground PC OpenCV -> SNN interface."""

    gray: np.ndarray        # (H, W) float32 in [0, 1], striped walls for T4/T5 & LPLC2
    hoop_mask: np.ndarray   # (H, W) float32 in {0, 1}, color mask of all visible uncooled hoops
    hoop_dx: float          # [-1, 1] horizontal centroid of largest visible hoop (-1 left, +1 right)
    hoop_size: float        # [0, 1] apparent angular width of largest visible hoop in FOV
    hoop_visible: bool
    target_hoop_idx: int = -1


@dataclass
class StepResult:
    obs: VisualObservation
    reward: float
    done: bool
    info: dict


def _outer_walls() -> list[Segment]:
    w, l = 4.5, 7.5
    return [(0.0, 0.0, w, 0.0), (w, 0.0, w, l), (w, l, 0.0, l), (0.0, l, 0.0, 0.0)]


def zigzag_course() -> tuple[list[Segment], list[Hoop], tuple[float, float, float]]:
    """Return (outer walls, 4 alternating left/right hoops, start pose)."""
    hoops = [
        Hoop(1.4, 2.0, 0.0, 1.0, width=1.0),
        Hoop(3.1, 3.4, 0.0, 1.0, width=1.0),
        Hoop(1.4, 4.8, 0.0, 1.0, width=1.0),
        Hoop(3.1, 6.2, 0.0, 1.0, width=1.0),
    ]
    return _outer_walls(), hoops, (2.25, 0.8, math.pi / 2)


def corner_course() -> tuple[list[Segment], list[Hoop], tuple[float, float, float]]:
    """Return (outer walls, 90-degree right-turn corner hoops, start pose)."""
    hoops = [
        Hoop(1.12, 2.6, 0.0, 1.0, width=1.0),
        Hoop(1.12, 4.8, 0.0, 1.0, width=1.0),
        Hoop(2.6, 6.3, 1.0, 0.0, width=1.1),
        Hoop(3.6, 6.3, 1.0, 0.0, width=1.1),
    ]
    return _outer_walls(), hoops, (1.12, 0.8, math.pi / 2)


def open_hoop_loop() -> tuple[list[Segment], list[Hoop], tuple[float, float, float]]:
    """Return (outer walls only, 12-hoop smooth oval loop, start pose) in 4.5m x 7.5m."""
    cx0, cy0 = 2.25, 3.75
    rx, ry = 1.35, 2.65
    n_hoops = 12
    hoops: list[Hoop] = []
    for k in range(n_hoops):
        phi = math.pi - k * (2.0 * math.pi / n_hoops)
        cx = cx0 + rx * math.cos(phi)
        cy = cy0 + ry * math.sin(phi)
        tx = rx * math.sin(phi)
        ty = -ry * math.cos(phi)
        norm = math.hypot(tx, ty)
        hoops.append(Hoop(cx, cy, tx / norm, ty / norm, width=1.05))
    return _outer_walls(), hoops, (0.90, 2.75, math.pi / 2)


def default_hoop_course() -> tuple[list[Segment], list[Hoop], tuple[float, float, float]]:
    """Return (wall segments with divider, hoops, start pose) for the 4.5m x 7.5m U-course."""
    w, l, mid = 4.5, 7.5, 2.25
    walls: list[Segment] = [
        (0.0, 0.0, w, 0.0),
        (w, 0.0, w, l),
        (w, l, 0.0, l),
        (0.0, l, 0.0, 0.0),
        (mid, 0.0, mid, 5.5),
    ]
    hoops = [
        Hoop(1.12, 2.4, 0.0, 1.0, width=1.0),
        Hoop(1.12, 4.6, 0.0, 1.0, width=1.0),
        Hoop(2.25, 6.5, 1.0, 0.0, width=1.1),
        Hoop(3.38, 4.6, 0.0, -1.0, width=1.0),
        Hoop(3.38, 2.4, 0.0, -1.0, width=1.0),
    ]
    return walls, hoops, (1.12, 0.7, math.pi / 2)


def _ray_segment_hit(
    x: float, y: float, dx: float, dy: float, seg: Segment
) -> tuple[float, float] | None:
    """Return (distance t, normalized segment coord u in [0,1]) if ray hits segment."""
    x1, y1, x2, y2 = seg
    ex, ey = x2 - x1, y2 - y1
    den = dx * ey - dy * ex
    if abs(den) < 1e-9:
        return None
    t = ((x1 - x) * ey - (y1 - y) * ex) / den
    u = ((x1 - x) * dy - (y1 - y) * dx) / den
    if t > 1e-5 and 0.0 <= u <= 1.0:
        return t, u
    return None


def _segments_cross_any(
    p0: tuple[float, float], p1: tuple[float, float], hoop: Hoop
) -> bool:
    """Return True if movement p0 -> p1 crosses the hoop opening in either direction."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return False
    x1, y1, x2, y2 = hoop.endpoints()
    ex, ey = x2 - x1, y2 - y1
    den = dx * ey - dy * ex
    if abs(den) < 1e-9:
        return False
    t = ((x1 - p0[0]) * ey - (y1 - p0[1]) * ex) / den
    u = ((x1 - p0[0]) * dy - (y1 - p0[1]) * dx) / den
    return 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0


class CorridorEnv:
    """2D classroom simulator where any visible hoop can be recognized and passed freely."""

    def __init__(
        self,
        height: int = 12,
        width: int = 16,
        fov_deg: float = 110.0,
        dt: float = 0.1,
        max_speed: float = 0.7,
        max_yaw_rate: float = 3.0,
        radius: float = 0.12,
        max_steps: int = 600,
        course: str = "open_loop",
        loop_hoops: bool | None = None,
        randomize: bool = False,
        hoop_cooldown_steps: int = 30,
        seed: int | None = None,
    ) -> None:
        self.h, self.w = height, width
        self.fov = math.radians(fov_deg)
        self.dt, self.max_speed, self.max_yaw_rate = dt, max_speed, max_yaw_rate
        self.radius, self.max_steps = radius, max_steps
        self.course = course
        self.randomize = randomize
        self.hoop_cooldown_steps = hoop_cooldown_steps
        if course == "u_turn":
            self.walls, base_hoops, self.start = default_hoop_course()
        elif course == "zigzag":
            self.walls, base_hoops, self.start = zigzag_course()
        elif course == "corner":
            self.walls, base_hoops, self.start = corner_course()
        else:
            self.walls, base_hoops, self.start = open_hoop_loop()
        # Any-hoop timed run always runs continuously until max_steps or collision
        self.loop_hoops = True if loop_hoops is None else loop_hoops
        self._base_hoops = base_hoops
        self.hoops = list(base_hoops)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def _cast_wall(self, x: float, y: float, ang: float) -> tuple[float, float]:
        dx, dy = math.cos(ang), math.sin(ang)
        best, tex = 1e9, 0.0
        for seg in self.walls:
            hit = _ray_segment_hit(x, y, dx, dy, seg)
            if hit is not None and hit[0] < best:
                x1, y1, x2, y2 = seg
                best = hit[0]
                tex = hit[1] * math.hypot(x2 - x1, y2 - y1)
        return best, tex

    def nearest_wall_dist(self) -> float:
        d = 1e9
        for (x1, y1, x2, y2) in self.walls:
            ex, ey = x2 - x1, y2 - y1
            t = max(0.0, min(1.0, ((self.x - x1) * ex + (self.y - y1) * ey) / (ex * ex + ey * ey)))
            d = min(d, math.hypot(self.x - (x1 + t * ex), self.y - (y1 + t * ey)))
        return d

    def render(self) -> VisualObservation:
        gray = np.zeros((self.h, self.w), dtype=np.float32)
        hoop_mask = np.zeros((self.h, self.w), dtype=np.float32)
        horizon = self.h / 2.0

        # Per-hoop visible column sets for Winner-Take-All largest-contour tracking
        hoop_cols: dict[int, list[int]] = {i: [] for i in range(len(self.hoops))}
        hoop_min_dist: dict[int, float] = {i: 1e9 for i in range(len(self.hoops))}
        hoop_segs = [h.endpoints() for h in self.hoops]

        for c in range(self.w):
            ang = self.theta + self.fov / 2.0 - (c + 0.5) * self.fov / self.w
            cos_rel = math.cos(ang - self.theta)
            rdx, rdy = math.cos(ang), math.sin(ang)
            wall_dist, tex = self._cast_wall(self.x, self.y, ang)
            wall_perp = max(wall_dist * cos_rel, 0.05)
            half_wall = min(horizon, 0.5 * self.h / wall_perp)
            stripe = 1.0 if int(tex / 0.25) % 2 == 0 else 0.15
            shade = max(0.35, 1.0 - wall_perp / 9.0)

            for r in range(self.h):
                if abs(r + 0.5 - horizon) <= half_wall:
                    gray[r, c] = stripe * shade
                else:
                    gray[r, c] = 0.55 if r < horizon else 0.30

            # Project ALL uncooled hoops that are unoccluded by walls
            for i, h_seg in enumerate(hoop_segs):
                if self.hoop_cooldowns[i] > 0:
                    continue
                hit = _ray_segment_hit(self.x, self.y, rdx, rdy, h_seg)
                if hit is not None and hit[0] < wall_dist:
                    hoop_cols[i].append(c)
                    if hit[0] < hoop_min_dist[i]:
                        hoop_min_dist[i] = hit[0]
                    h_perp = max(hit[0] * cos_rel, 0.05)
                    half_h = min(horizon, 0.45 * self.h / h_perp)
                    u = hit[1]
                    is_rim_col = (u < 0.18) or (u > 0.82)
                    for r in range(self.h):
                        dy_pix = abs(r + 0.5 - horizon)
                        if dy_pix <= half_h and (is_rim_col or dy_pix >= half_h * 0.72):
                            hoop_mask[r, c] = 1.0

        # Winner-Take-All: pick the visible hoop with largest apparent width (closest tie-breaker)
        best_idx = -1
        best_score = (-1, -1e9)
        for i, cols in hoop_cols.items():
            if not cols:
                continue
            score = (len(cols), -hoop_min_dist[i])
            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx >= 0:
            cols_arr = np.array(hoop_cols[best_idx], dtype=np.float32)
            hoop_visible = True
            hoop_dx = float((cols_arr.mean() + 0.5) / self.w * 2.0 - 1.0)
            hoop_size = float(len(cols_arr) / self.w)
            self.hoop_idx = best_idx
        else:
            hoop_visible = False
            hoop_dx = 0.0
            hoop_size = 0.0

        return VisualObservation(
            gray=gray,
            hoop_mask=hoop_mask,
            hoop_dx=hoop_dx,
            hoop_size=hoop_size,
            hoop_visible=hoop_visible,
            target_hoop_idx=best_idx,
        )

    def reset(self) -> VisualObservation:
        x, y, th = self.start
        self.x = x + float(self.rng.uniform(-0.15, 0.15))
        self.y = y
        self.theta = th + float(self.rng.uniform(-0.12, 0.12))
        if self.randomize:
            jittered: list[Hoop] = []
            for h in self._base_hoops:
                cx = float(np.clip(h.cx + self.rng.uniform(-0.25, 0.25), 0.7, 3.8))
                cy = float(np.clip(h.cy + self.rng.uniform(-0.25, 0.25), 0.7, 6.8))
                d_ang = float(self.rng.uniform(-0.26, 0.26))
                nx = h.nx * math.cos(d_ang) - h.ny * math.sin(d_ang)
                ny = h.nx * math.sin(d_ang) + h.ny * math.cos(d_ang)
                jittered.append(Hoop(cx, cy, nx, ny, h.width))
            self.hoops = jittered
        else:
            self.hoops = list(self._base_hoops)
        self.hoop_cooldowns = [0] * len(self.hoops)
        self.last_passed_hoop = -1
        self.hoop_idx = 0
        self.hoops_passed = 0
        self.steps = 0
        return self.render()

    def step(self, yaw_cmd: float, forward_cmd: float) -> StepResult:
        prev_pos = (self.x, self.y)
        yaw_clipped = float(np.clip(yaw_cmd, -1.0, 1.0))
        fwd_clipped = float(np.clip(forward_cmd, 0.0, 1.0))

        self.theta -= yaw_clipped * self.max_yaw_rate * self.dt
        speed = fwd_clipped * self.max_speed
        self.x += math.cos(self.theta) * speed * self.dt
        self.y += math.sin(self.theta) * speed * self.dt
        self.steps += 1

        for i in range(len(self.hoop_cooldowns)):
            if self.hoop_cooldowns[i] > 0:
                self.hoop_cooldowns[i] -= 1

        wall_d = self.nearest_wall_dist()
        collided = wall_d < self.radius

        # Straight / forward cruise reward (stronger forward drive incentive)
        reward = 0.14 * fwd_clipped * (1.0 - 0.4 * abs(yaw_clipped))
        if wall_d < 0.30:
            reward -= (0.30 - wall_d) * 1.5

        # Check passing ANY uncooled hoop in either direction
        passed_hoop = False
        for i, hoop in enumerate(self.hoops):
            if self.hoop_cooldowns[i] == 0 and _segments_cross_any(prev_pos, (self.x, self.y), hoop):
                passed_hoop = True
                self.hoops_passed += 1
                self.hoop_cooldowns[i] = self.hoop_cooldown_steps
                reward += 6.0 if i != self.last_passed_hoop else 2.0
                self.last_passed_hoop = i
                break

        obs = self.render()
        if obs.hoop_visible:
            reward += 0.10 * (1.0 - abs(obs.hoop_dx))

        if collided:
            reward -= 0.5

        done = collided or self.steps >= self.max_steps
        info = {
            "collided": collided,
            "success": (not collided) and self.steps >= self.max_steps,
            "passed_hoop": passed_hoop,
            "hoops_passed": self.hoops_passed,
            "hoop_idx": self.hoop_idx,
            "target_hoop_idx": obs.target_hoop_idx,
            "wall_dist": wall_d,
            "hoop_visible": obs.hoop_visible,
            "hoop_dx": obs.hoop_dx,
        }
        return StepResult(obs=obs, reward=reward, done=done, info=info)
