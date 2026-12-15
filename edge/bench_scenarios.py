"""Scenario test bench for the anomaly engine (no camera needed).

Generates realistic pose streams for hospital-bed scenarios and runs them through the
real VisionAnomalyEngine, across camera distance, camera angle, frame rate, landmark
jitter and random frame dropouts. Reports, per scenario:
  detected  - runs where the expected label appeared (positives)
  false     - runs where a label that must NOT appear did (negatives and positives)
  latency   - median seconds from the event to the first expected label

    python edge/bench_scenarios.py            # full sweep
    python edge/bench_scenarios.py --quick    # smaller sweep

This is SIMULATED data: it finds logic and robustness bugs, it does not replace
testing on real people and real cameras.
"""

from __future__ import annotations

import argparse
import math
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

from anomaly_engine import (  # noqa: E402
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    BedBox,
    LandmarkPoint,
    VisionAnomalyEngine,
)

BED = BedBox(0.20, 0.25, 0.80, 0.75)


# --------------------------------------------------------------------------- body model

@dataclass
class Pose:
    """Body state in frame coordinates. All lengths scale with `s` (camera distance)."""

    mx: float
    my: float
    torso: float  # degrees from vertical (0 upright, 90 lying, side view)
    gap: float = 1.0  # nose height above shoulders, 1 = normal, ~0.1 = head slumped
    facing: float = 1.0  # apparent shoulder width factor (side view ~0.35-0.45)
    knee_out: float = 0.0  # 0 = knees under the body, 1 = thighs forward over the bed edge
    knee_vis: float = 0.3  # knees often under a blanket
    hip_vis: float = 0.85
    visible: bool = True
    torso_len_f: float = 1.0  # <1 = foreshortened (lying, seen from the foot of the bed)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def blend(p: Pose, q: Pose, t: float) -> Pose:
    t = max(0.0, min(1.0, t))
    t = t * t * (3 - 2 * t)  # smoothstep: bodies accelerate and decelerate
    return Pose(
        lerp(p.mx, q.mx, t), lerp(p.my, q.my, t), lerp(p.torso, q.torso, t), lerp(p.gap, q.gap, t),
        lerp(p.facing, q.facing, t), lerp(p.knee_out, q.knee_out, t), lerp(p.knee_vis, q.knee_vis, t),
        lerp(p.hip_vis, q.hip_vis, t), q.visible if t > 0.5 else p.visible,
        lerp(p.torso_len_f, q.torso_len_f, t),
    )


def landmarks(p: Pose, s: float, rng: random.Random, jitter: float, side: int = 1) -> dict[int, LandmarkPoint] | None:
    if not p.visible:
        return None
    sw0, L = 0.20 * s, 0.25 * s * p.torso_len_f
    th = math.radians(p.torso)
    ux, uy = math.sin(th) * side, math.cos(th)  # M -> hips
    px, py = math.cos(th), -math.sin(th) * side  # across the shoulders
    half = sw0 * p.facing * 0.5

    def n(v: float) -> float:
        return v + rng.gauss(0, jitter * s)

    def vis(base: float) -> float:
        return max(0.0, min(1.0, base + rng.gauss(0, 0.04)))

    out: dict[int, LandmarkPoint] = {}
    ls = (p.mx - px * half, p.my - py * half)
    rs = (p.mx + px * half, p.my + py * half)
    out[LEFT_SHOULDER] = LandmarkPoint(n(ls[0]), n(ls[1]), vis(0.95))
    out[RIGHT_SHOULDER] = LandmarkPoint(n(rs[0]), n(rs[1]), vis(0.95))
    head = 0.5 * sw0 * p.gap
    out[NOSE] = LandmarkPoint(n(p.mx - ux * head), n(p.my - uy * head), vis(0.95))
    for sh, e_idx, w_idx in ((ls, LEFT_ELBOW, LEFT_WRIST), (rs, RIGHT_ELBOW, RIGHT_WRIST)):
        ex, ey = sh[0] + ux * 0.55 * L, sh[1] + uy * 0.55 * L
        out[e_idx] = LandmarkPoint(n(ex), n(ey), vis(0.85))
        out[w_idx] = LandmarkPoint(n(ex + ux * 0.4 * L), n(ey + uy * 0.4 * L), vis(0.8))
    hx, hy = p.mx + ux * L, p.my + uy * L
    for sign, h_idx, k_idx in ((-1, LEFT_HIP, LEFT_KNEE), (1, RIGHT_HIP, RIGHT_KNEE)):
        hxx, hyy = hx + sign * px * half * 0.8, hy + sign * py * half * 0.8
        out[h_idx] = LandmarkPoint(n(hxx), n(hyy), vis(p.hip_vis))
        # Knee: straight down the body, or forward (thighs horizontal) when sitting on the edge.
        kx = hxx + lerp(ux * 0.9 * L, side * 0.9 * L, p.knee_out)
        ky = hyy + lerp(uy * 0.9 * L, 0.05 * L, p.knee_out)
        out[k_idx] = LandmarkPoint(n(kx), n(ky), vis(p.knee_vis))
    return out


# ------------------------------------------------------------------------- scenarios

@dataclass
class Scenario:
    name: str
    duration: float
    keyframes: Callable[[float, str], list[tuple[float, Pose]]]
    expect: set[str] = field(default_factory=set)  # labels that MUST appear
    forbid: set[str] = field(default_factory=set)  # labels that must NOT appear
    event_t: float = 0.0  # latency is measured from here
    osc: Callable[[float, float], tuple[float, float]] | None = None  # extra M motion (dx, dy) * s
    hidden_after: float | None = None  # pose not visible from this time on
    hand: Callable[[float], float] | None = None  # wrist wave amplitude (body widths) at time t
    response_window: tuple[float, float] | None = None  # reported movement must reach 0.08 here


def postures(view: str, s: float):
    side_f = 0.4 if view == "side" else 1.0
    lie_torso = 90.0 if view == "side" else 18.0  # a lying body seen from the foot looks ~upright
    sw0 = 0.2 * s

    def lie(x: float, y: float, **kw) -> Pose:
        return Pose(x, y, lie_torso, facing=0.35 if view == "side" else 1.0, hip_vis=0.7,
                    torso_len_f=1.0 if view == "side" else 0.5, **kw)

    def sit(x: float, y: float, **kw) -> Pose:
        return Pose(x, y, 5.0, facing=side_f, **kw)

    def stand(x: float, y: float, **kw) -> Pose:
        return Pose(x, y, 0.0, facing=side_f, knee_vis=0.85, **kw)

    return lie, sit, stand, sw0


def kf_sleep(s, view):
    lie, *_ = postures(view, s)
    return [(0, lie(0.45, 0.55)), (60, lie(0.45, 0.55))]


def kf_roll_over(s, view):
    lie, *_ = postures(view, s)
    a, b = lie(0.45, 0.55), lie(0.45 + 0.04 * s, 0.55)
    b.facing = 0.8
    return [(0, a), (10, a), (12.5, b), (40, b)]


def kf_sit_eat(s, view):
    _, sit, _, _ = postures(view, s)
    return [(0, sit(0.47, 0.45)), (60, sit(0.47, 0.45))]


def kf_chair(s, view):
    _, sit, stand, sw0 = postures(view, s)
    up = stand(0.90, 0.40)
    down = sit(0.90, 0.40 + 1.1 * sw0, knee_out=1.0, knee_vis=0.85)
    return [(0, up), (5, up), (5.8, down), (40, down)]


def kf_chair_plop(s, view):
    """Walk over to the chair and drop heavily into it (bigger drop than a bed roll-off)."""
    _, sit, stand, sw0 = postures(view, s)
    a, b2 = stand(0.82, 0.40), stand(0.95, 0.40)  # ~1.3 body-widths/s: a normal walk
    down = sit(0.95, 0.40 + 1.45 * sw0, knee_out=1.0, knee_vis=0.85)
    return [(0, a), (1.5, b2), (3.0, b2), (3.6, down), (40, down)]


def kf_normal_exit(s, view):
    lie, sit, stand, sw0 = postures(view, s)
    return [
        (0, lie(0.50, 0.55)), (5, lie(0.50, 0.55)),
        (8, sit(0.50, 0.45)), (11, sit(0.74, 0.47, knee_out=1.0, knee_vis=0.85)),
        (14, sit(0.74, 0.47, knee_out=1.0, knee_vis=0.85)),
        (15.5, stand(0.86, 0.45 - 1.0 * sw0)), (19, stand(1.05, 0.45 - 1.0 * sw0)),
        (19.5, stand(1.08, 0.45 - 1.0 * sw0, visible=False)), (35, stand(1.08, 0.4, visible=False)),
    ]


def kf_lie_back(s, view):
    lie, sit, *_ = postures(view, s)
    sw0 = 0.2 * s  # lying back lowers the shoulders ~half a body-width
    return [(0, sit(0.47, 0.45)), (10, sit(0.47, 0.45)), (12.5, lie(0.45, 0.45 + 0.5 * sw0)), (45, lie(0.45, 0.45 + 0.5 * sw0))]


def kf_roll_off(s, view):
    lie, *_ = postures(view, s)
    sw0 = 0.2 * s
    bed = lie(0.68, 0.62)
    floor = lie(0.88, 0.62 + 1.5 * sw0)
    floor.hip_vis = 0.8
    return [(0, bed), (8, bed), (8.7, floor), (30, floor)]


def kf_collapse(s, view):
    lie, sit, stand, sw0 = postures(view, s)
    edge = sit(0.74, 0.47, knee_out=1.0, knee_vis=0.85)
    up = stand(0.88, 0.45 - 1.0 * sw0)
    floor = lie(0.90, 0.45 + 1.6 * sw0)
    floor.hip_vis = 0.8
    return [(0, sit(0.5, 0.45)), (3, sit(0.5, 0.45)), (5, edge), (8, edge), (9.5, up), (11, up), (11.6, floor), (35, floor)]


def kf_slump(s, view):
    _, sit, _, sw0 = postures(view, s)
    upright = sit(0.47, 0.45)
    slumped = Pose(0.47, 0.45 + 0.3 * sw0, 25.0, gap=0.1, facing=upright.facing)
    return [(0, upright), (8, upright), (8.5, slumped), (40, slumped)]


def kf_agitation(s, view):
    lie, *_ = postures(view, s)
    return [(0, lie(0.45, 0.55)), (30, lie(0.45, 0.55))]


def osc_agitation(t: float, s: float) -> tuple[float, float]:
    if 5 <= t <= 20:  # 15 s of vigorous thrashing, 1.5 Hz, amplitude varying +/-20%
        a = 0.12 * (0.95 + 0.2 * math.sin(t * 0.7))
        return a * math.sin(2 * math.pi * 1.5 * t), 0.4 * a * math.sin(2 * math.pi * 1.1 * t)
    return 0.0, 0.0


def osc_restless_burst(t: float, s: float) -> tuple[float, float]:
    if 10 <= t <= 14:  # 4 s burst (spec: under ~4 s must be filtered out)
        return 0.12 * math.sin(2 * math.pi * 1.5 * t), 0.05 * math.sin(2 * math.pi * 1.1 * t)
    return 0.0, 0.0


def osc_eat(t: float, s: float) -> tuple[float, float]:
    # leaning to eat / reaching for a cup: slow sway
    return 0.02 * math.sin(2 * math.pi * 0.3 * t), 0.015 * math.sin(2 * math.pi * 0.2 * t)


def osc_breathe(t: float, s: float) -> tuple[float, float]:
    return 0.0, 0.004 * math.sin(2 * math.pi * (14 / 60) * t)


def kf_exit_attempt(s, view):
    lie, sit, *_ = postures(view, s)
    edge = sit(0.74, 0.47, knee_out=1.0, knee_vis=0.85)
    return [(0, lie(0.5, 0.55)), (5, lie(0.5, 0.55)), (8, sit(0.5, 0.45)), (10, edge), (25, edge)]


ALARMS = {"BED_FALL", "SILENT_SLUMP", "AGITATION", "BED_EXIT_ATTEMPT"}

SCENARIOS = [
    # ---- must stay quiet
    Scenario("sleep (60 s still)", 60, kf_sleep, forbid=ALARMS, osc=osc_breathe),
    Scenario("roll over in bed", 40, kf_roll_over, forbid=ALARMS, osc=osc_breathe),
    Scenario("sit up and eat", 60, kf_sit_eat, forbid=ALARMS, osc=osc_eat),
    Scenario("sit on chair by bed", 40, kf_chair, forbid=ALARMS),
    Scenario("walk over, drop into chair", 40, kf_chair_plop, forbid=ALARMS),
    Scenario("lie back down to sleep", 45, kf_lie_back, forbid=ALARMS, osc=osc_breathe),
    Scenario("4 s restless burst", 30, kf_agitation, forbid=ALARMS, osc=osc_restless_burst),
    Scenario("get up and walk away", 35, kf_normal_exit, expect={"BED_EXIT_ATTEMPT"}, forbid={"BED_FALL", "SILENT_SLUMP", "AGITATION"}, event_t=11),
    # ---- must alarm
    Scenario("roll off bed", 30, kf_roll_off, expect={"BED_FALL"}, forbid={"SILENT_SLUMP", "AGITATION"}, event_t=8.7),
    Scenario("roll off, out of view", 30, kf_roll_off, expect={"BED_FALL"}, forbid={"SILENT_SLUMP", "AGITATION"}, event_t=8.7, hidden_after=8.9),
    Scenario("stand then collapse", 35, kf_collapse, expect={"BED_EXIT_ATTEMPT", "BED_FALL"}, forbid={"SILENT_SLUMP", "AGITATION"}, event_t=11.6),
    Scenario("silent slump", 40, kf_slump, expect={"SILENT_SLUMP"}, forbid={"BED_FALL", "AGITATION"}, event_t=8.5),
    Scenario("thrashing 15 s", 30, kf_agitation, expect={"AGITATION"}, forbid={"BED_FALL", "SILENT_SLUMP"}, event_t=5, osc=osc_agitation),
    Scenario(
        "slump, answers with hand", 30, kf_slump, expect={"SILENT_SLUMP"}, forbid={"BED_FALL", "AGITATION"},
        event_t=8.5, hand=lambda t: 0.5 if 21.0 <= t <= 23.0 else 0.0, response_window=(21.0, 24.0),
    ),
    Scenario("sit at bed edge", 25, kf_exit_attempt, expect={"BED_EXIT_ATTEMPT"}, forbid={"BED_FALL", "SILENT_SLUMP", "AGITATION"}, event_t=10),
]


# ----------------------------------------------------------------------------- runner

@dataclass
class RunResult:
    labels_first: dict[str, float]
    breathing_seen: bool
    responded: bool | None = None


def run_one(sc: Scenario, *, scale: float, view: str, fps: float, jitter: float, drop_p: float, seed: int) -> RunResult:
    rng = random.Random(seed)
    engine = VisionAnomalyEngine(BED)
    kfs = sc.keyframes(scale, view)
    t, dt = 0.0, 1.0 / fps
    first: dict[str, float] = {}
    breathing = False
    responded: bool | None = None
    k = 0
    while t <= sc.duration:
        while k + 1 < len(kfs) and t >= kfs[k + 1][0]:
            k += 1
        if k + 1 < len(kfs):
            (t0, p0), (t1, p1) = kfs[k], kfs[k + 1]
            pose = blend(p0, p1, (t - t0) / max(1e-6, t1 - t0))
        else:
            pose = kfs[-1][1]
        if sc.osc:
            dx, dy = sc.osc(t, scale)
            pose = Pose(**{**pose.__dict__, "mx": pose.mx + dx * scale, "my": pose.my + dy * scale})
        if sc.hidden_after is not None and t >= sc.hidden_after:
            pose = Pose(**{**pose.__dict__, "visible": False})
        lm = None if rng.random() < drop_p else landmarks(pose, scale, rng, jitter)
        if lm is not None and sc.hand is not None:
            amp = sc.hand(t) * 0.2 * scale
            if amp:
                for w in (LEFT_WRIST, RIGHT_WRIST):
                    p0 = lm[w]
                    lm[w] = LandmarkPoint(p0.x + amp * math.sin(2 * math.pi * 1.5 * t), p0.y, 0.9)
        frame = engine.process(lm, 1000.0 + t)
        if sc.response_window and sc.response_window[0] <= t <= sc.response_window[1]:
            responded = (responded or False) or frame.movement_velocity >= 0.08
        if frame.anomaly_type != "NORMAL" and frame.anomaly_type not in first:
            first[frame.anomaly_type] = t
        breathing = breathing or frame.respiration_bpm is not None
        t += dt
    return RunResult(first, breathing, responded)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default=None, help="substring of scenario name")
    ap.add_argument("--stress", action="store_true", help="3x jitter and 10%% dropped frames")
    args = ap.parse_args()

    scales = [0.5, 1.0] if args.quick else [0.4, 0.7, 1.0, 1.3]
    views = ["side", "front"]
    fpss = [15.0] if args.quick else [10.0, 15.0, 30.0]
    jitters = [0.004] if args.quick else [0.003, 0.007]
    seeds = [1] if args.quick else [1, 2]
    drop_p = 0.03
    if args.stress:
        jitters, drop_p, seeds = [0.012, 0.02], 0.10, [1]

    t_start = time.time()
    print(f"{'scenario':26} {'view':5} {'detected':>9} {'false':>7} {'latency':>8}  notes")
    total_fail = 0
    for sc in SCENARIOS:
        if args.only and args.only not in sc.name:
            continue
        for view in views:
            runs = det = false = 0
            lat: list[float] = []
            notes: dict[str, int] = {}
            for scale in scales:
                for fps in fpss:
                    for jit in jitters:
                        for seed in seeds:
                            r = run_one(sc, scale=scale, view=view, fps=fps, jitter=jit, drop_p=drop_p, seed=seed)
                            runs += 1
                            got = set(r.labels_first)
                            if sc.response_window and not r.responded:
                                notes[f"hand not seen@s{scale}"] = notes.get(f"hand not seen@s{scale}", 0) + 1
                                got = set()  # counts as a miss: the check would say "unresponsive"
                            if sc.expect and sc.expect <= got:
                                det += 1
                                lat.append(max(r.labels_first[e] for e in sc.expect) - sc.event_t)
                            bad = got & sc.forbid
                            if bad:
                                false += 1
                                for b in bad:
                                    notes[f"{b}@s{scale}"] = notes.get(f"{b}@s{scale}", 0) + 1
                            if sc.expect and not sc.expect <= got:
                                for m in sc.expect - got:
                                    notes[f"miss {m}@s{scale}"] = notes.get(f"miss {m}@s{scale}", 0) + 1
            det_s = f"{det}/{runs}" if sc.expect else "-"
            lat_s = f"{statistics.median(lat):.1f}s" if lat else "-"
            note_s = ", ".join(f"{k} x{v}" for k, v in sorted(notes.items(), key=lambda kv: -kv[1])[:4])
            if false or (sc.expect and det < runs):
                total_fail += 1
            print(f"{sc.name:26} {view:5} {det_s:>9} {f'{false}/{runs}':>7} {lat_s:>8}  {note_s}")
    print(f"\n{total_fail} scenario/view rows with misses or false alarms  ({time.time() - t_start:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
