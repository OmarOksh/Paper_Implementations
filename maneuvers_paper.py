"""
Maneuvers defined the way the paper defines them
(Tal, Ryou & Karaman, IEEE T-RO 39(6) 2023, Sec. VI-A, Figs. 9-14).

The paper does NOT sample a geometric curve into many waypoints. Each maneuver is
specified by:
  * static hover at the start and end point (position fixed, all derivatives zero),
  * a handful (2-4) of intermediate waypoints, and
  * VELOCITY CONSTRAINTS at those intermediate waypoints (the "5 m/s" arrows in the
    figures), which pin speed and direction but leave the shape free.

The curve between constrained waypoints then emerges from snap minimisation. This is
what lets the climbing turn put "the entire 270 deg turn and 1 m climb" between just
two waypoints, and what makes the resulting trajectories genuinely aerobatic rather
than a prescribed arc.

Each generator returns a dict with
  waypoints : (M+1,3) NED positions          knots  : (M+1,) nominal times
  yaw       : (M+1,) flat-output yaw [rad]   vel_at : {index: (3,) velocity}
  v0, v1    : endpoint velocities (zero = static hover)
Feed straight to `min_snap_trajectory(..., vel_at=..., v0=..., v1=...)` or to
`time_optimal_scale(..., vel_at=...)`.

Reference values the paper reports for these maneuvers are in `PAPER_TABLE_III`.
"""
import numpy as np

# Table III of the paper: reference-trajectory properties (NOT flight-test error).
# max speed [m/s], max load |a - i_z g| [g], max angular rate [deg/s]
PAPER_TABLE_III = {
    "loop":                     dict(v=3.8, load=2.4, rate=665),
    "knife_edge":               dict(v=5.0, load=1.1, rate=376),
    "climbing_turn":            dict(v=5.3, load=3.1, rate=647),
    "immelmann":                dict(v=6.0, load=2.1, rate=538),
    "split_s":                  dict(v=5.0, load=1.4, rate=415),
    "differential_thrust_turn": dict(v=8.0, load=1.6, rate=312),
}


def _pack(name, wp, yaw, knots, vel_at):
    wp = np.asarray(wp, float)
    return dict(name=name, waypoints=wp, yaw=np.asarray(yaw, float),
                knots=np.asarray(knots, float), vel_at=vel_at,
                v0=np.zeros(3), v1=np.zeros(3))     # static hover at both ends


def loop(radius=1.6, speed=4.0, run_in=2.0, alt=2.0):
    """Full vertical loop, entered and exited from static hover (paper Fig. 9).

    Velocity DIRECTION constraints at loop entry/exit; the loop itself is carried by
    four points around the circle so the vehicle must go over the top inverted.
    """
    z0 = -alt
    entry = np.array([0.0, 0.0, z0])
    # circle in the x-alt plane, centred above the entry point
    cx, cz = run_in + 0.0, z0 - radius
    th = np.array([-np.pi / 2, 0.0, np.pi / 2, np.pi])          # bottom, front, top, back
    circ = np.c_[cx + radius * np.cos(th), np.zeros(4), cz + radius * np.sin(th)]
    wp = np.vstack([entry, circ, [cx, 0.0, cz - radius],        # close the loop at top->bottom
                    [cx + run_in, 0.0, z0]])
    # simpler, robust ordering: hover -> bottom -> right -> top -> left -> bottom -> hover
    wp = np.vstack([
        entry,
        [cx, 0.0, z0],                       # loop bottom (entry)
        [cx + radius, 0.0, cz],              # right side
        [cx, 0.0, cz - radius],              # top (inverted)
        [cx - radius, 0.0, cz],              # left side
        [cx, 0.0, z0],                       # loop bottom (exit)
        [cx + run_in, 0.0, z0],              # hover exit
    ])
    yaw = np.zeros(len(wp))                  # vertical plane: pure pitch, wing horizontal
    vel_at = {1: [speed, 0, 0], 5: [speed, 0, 0]}     # direction constraints at entry/exit
    d = np.linalg.norm(np.diff(wp, axis=0), axis=1)
    knots = np.concatenate([[0], np.cumsum(d / speed)])
    return _pack("loop", wp, yaw, knots, vel_at)


def knife_edge(length=8.0, speed=5.0, run=2.0, alt=2.0):
    """Coordinated -> knife-edge -> coordinated on a straight line (paper Fig. 11).

    Straight path; the maneuver is entirely in the YAW reference, which rotates by
    pi/2 to put the wing edge-on to the airflow and back.
    """
    z0 = -alt
    xs = [0.0, run, run + length / 3, run + 2 * length / 3, run + length, run + length + run]
    wp = np.c_[xs, np.zeros(6), np.full(6, z0)]
    # coordinated flight along +x is psi = pi/2 here; knife edge rotates by -pi/2 -> 0
    yaw = np.array([np.pi / 2, np.pi / 2, 0.0, 0.0, np.pi / 2, np.pi / 2])
    vel_at = {1: [speed, 0, 0], 2: [speed, 0, 0], 3: [speed, 0, 0], 4: [speed, 0, 0]}
    d = np.linalg.norm(np.diff(wp, axis=0), axis=1)
    knots = np.concatenate([[0], np.cumsum(d / speed)])
    return _pack("knife_edge", wp, yaw, knots, vel_at)


def climbing_turn(radius=1.2, speed=5.0, climb=1.0, run=2.0, alt=2.0):
    """270 deg climbing turn (paper Fig. 12): the ENTIRE turn and 1 m climb happen
    between two waypoints that enforce straight, coordinated flight at 5 m/s.

    Paper: 11.3 m trajectory completed in 3.1 s, peak load 3.1 g, peak rate 647 deg/s.
    The default radius/run are chosen so the generated path length is ~11.3 m,
    matching the documented geometry (the paper does not publish waypoints).
    """
    z0 = -alt
    A = np.array([run, 0.0, z0])                       # entry to the turn, heading +x
    ctr = A + np.array([0.0, radius, 0.0])             # left turn centre
    B = ctr + np.array([-radius, 0.0, -climb])         # after 270 deg, heading -y
    wp = np.vstack([[0, 0, z0], A, B, B + np.array([0.0, -run, 0.0])])
    yaw = np.array([np.pi / 2, np.pi / 2, 0.0, 0.0])   # coordinated: psi = heading + pi/2
    vel_at = {1: [speed, 0, 0], 2: [0, -speed, 0]}     # straight & coordinated at both
    d = np.linalg.norm(np.diff(wp, axis=0), axis=1)
    # the middle "segment" is really a 270 deg arc, so give it arc length, not chord
    d[1] = 1.5 * np.pi * radius + climb
    knots = np.concatenate([[0], np.cumsum(d / speed)])
    return _pack("climbing_turn", wp, yaw, knots, vel_at)


def immelmann(radius=1.6, speed=6.0, run=2.0, alt=2.0):
    """Immelmann: half loop up then half roll (paper Fig. 13), 4 intermediate waypoints.

    Yaw sweeps the full range 0 -> pi during the half roll, as the paper describes.
    """
    z0 = -alt
    A = np.array([run, 0.0, z0])                       # entry, coordinated, +x
    top = np.array([run + radius, 0.0, z0 - 2 * radius])   # inverted at the top
    C = np.array([run, 0.0, z0 - 2 * radius])          # after half loop, heading -x, inverted
    D = C + np.array([-run, 0.0, 0.0])                 # rolled upright, heading -x
    wp = np.vstack([[0, 0, z0], A, top, C, D, D + np.array([-run, 0, 0])])
    # vertical-plane half loop with wing horizontal (psi=0), then roll to psi=pi
    yaw = np.array([0.0, 0.0, 0.0, 0.0, np.pi, np.pi])
    vel_at = {1: [speed, 0, 0], 3: [-speed, 0, 0], 4: [-speed, 0, 0]}
    d = np.linalg.norm(np.diff(wp, axis=0), axis=1)
    d[1] = np.pi * radius / 2 + radius                  # arc, not chord
    d[2] = np.pi * radius / 2 + radius
    knots = np.concatenate([[0], np.cumsum(d / speed)])
    return _pack("immelmann", wp, yaw, knots, vel_at)


def split_s(radius=1.6, speed=5.0, run=2.0, alt=5.0):
    """Split S: half roll then half loop down (paper Fig. 14), reversing direction."""
    z0 = -alt
    A = np.array([run, 0.0, z0])                       # entry, coordinated, +x
    B = A + np.array([run, 0.0, 0.0])                  # rolled inverted, still +x
    bot = np.array([B[0] + radius, 0.0, z0 + 2 * radius])
    C = np.array([B[0], 0.0, z0 + 2 * radius])         # after half loop, heading -x, upright
    wp = np.vstack([[0, 0, z0], A, B, bot, C, C + np.array([-run, 0, 0])])
    yaw = np.array([0.0, 0.0, np.pi, np.pi, np.pi, np.pi])
    vel_at = {1: [speed, 0, 0], 2: [speed, 0, 0], 4: [-speed, 0, 0]}
    d = np.linalg.norm(np.diff(wp, axis=0), axis=1)
    d[2] = np.pi * radius / 2 + radius
    d[3] = np.pi * radius / 2 + radius
    knots = np.concatenate([[0], np.cumsum(d / speed)])
    return _pack("split_s", wp, yaw, knots, vel_at)


def differential_thrust_turn(length=6.0, speed=8.0, sep=2.0, alt=2.0):
    """Turn without banking, using yaw / differential thrust (paper Sec. VI-A).

    Highest speed (8 m/s) but the LOWEST angular rate of the catalog, because the
    direction change is carried by yaw rather than by a tight banked arc.
    """
    z0 = -alt
    wp = np.array([[0, 0, z0],
                   [length, 0, z0],
                   [2 * length, sep, z0],
                   [3 * length, sep, z0]], float)
    yaw = np.array([np.pi / 2, np.pi / 2, np.pi / 2, np.pi / 2])
    vel_at = {1: [speed, 0, 0], 2: [speed, 0, 0]}
    d = np.linalg.norm(np.diff(wp, axis=0), axis=1)
    knots = np.concatenate([[0], np.cumsum(d / speed)])
    return _pack("differential_thrust_turn", wp, yaw, knots, vel_at)


CATALOG = {
    "loop": loop, "knife_edge": knife_edge, "climbing_turn": climbing_turn,
    "immelmann": immelmann, "split_s": split_s,
    "differential_thrust_turn": differential_thrust_turn,
}
