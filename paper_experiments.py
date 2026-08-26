"""
Replications of the published experiments in
  [P] Tal, Ryou & Karaman, "Aerobatic Trajectory Generation for a VTOL Fixed-Wing
      Aircraft Using Differential Flatness", IEEE T-RO 39(6), 2023.
  [G] Tal & Karaman, "Global Trajectory-tracking Control for a Tailsitter Flying Wing
      in Agile Uncoordinated Flight".

These are the checks worth trusting, because [P] and [G] publish numbers for them.
Each function returns raw arrays plus the paper's reported value, so a notebook or a
test can compare directly instead of eyeballing a plot.

What each experiment does and does NOT constrain:
  * `circular_trajectory` uses a closed-form flat output ([P] Table I) -- no
    minimum-snap, no time allocation, no waypoints. It therefore isolates the
    flatness transform + feasibility check, and is the cleanest test in the suite.
  * `hover_to_hover` adds minimum-snap and time-optimal scaling ([P] Eqs. 58-59).
  * `loop_speed_sweep` reproduces [P] Fig. 10, whose key qualitative feature is that
    feasibility is NON-MONOTONIC in speed.
  * `trim_comparison` checks steady-state attitude and actuator trim against the
    numbers quoted in [G] Sec. V-D.
"""
import numpy as np

from ..flatness.transform import FlatTransform
from ..trajgen.minsnap import min_snap_trajectory
from ..trajgen.feasibility import TailsitterFeasibility
from ..utils.rotation import quat_to_euler_zxy


# --------------------------------------------------------------------------- helpers
def circle_flat_output(radius, speed, yaw_mode, alt=3.0):
    """Closed-form circular flat output, exactly as tabulated in [P] Table I.

    With Omega = v / r, the position derivatives at the instant the velocity is along
    i_x are  v=[v,0,0], a=[0,-Omega v,0], jerk=[-Omega^2 v,0,0], snap=[0,Omega^3 v,0].
    Parameterising the whole circle reproduces those derivatives at every instant.

    yaw_mode:
      'coordinated' : psi =  -Omega t        (wing perpendicular to the tangent)
      'knife_edge'  : psi = pi/2 - Omega t   (wing tip along the tangent)
      'rolling'     : psi =  +Omega t        (yaw rotates the OPPOSITE way, so the
                                              vehicle rolls as it goes round)
    """
    Om = speed / radius

    def sigma(t):
        c, s = np.cos(Om * t), np.sin(Om * t)
        pos = np.array([radius * s, radius * c, -alt])
        vel = np.array([radius * Om * c, -radius * Om * s, 0.0])
        acc = np.array([-radius * Om ** 2 * s, -radius * Om ** 2 * c, 0.0])
        if yaw_mode == "coordinated":
            psi = -Om * t
        elif yaw_mode == "knife_edge":
            psi = np.pi / 2 - Om * t
        elif yaw_mode == "rolling":
            psi = +Om * t
        else:
            raise ValueError(yaw_mode)
        return pos, vel, acc, psi

    return sigma, Om


def _feasible_on_circle(cfg, radius, speed, yaw_mode, n=400):
    flat = FlatTransform(cfg)
    v = cfg.vehicle
    sigma, Om = circle_flat_output(radius, speed, yaw_mode)
    ts = np.linspace(0.0, 2 * np.pi / Om, n)
    ref = flat.reference(sigma, ts)
    sl = slice(5, -5)                      # drop one-sided gradient ends
    w = float(np.nanmax(np.maximum(ref["w1"][sl], ref["w2"][sl])))
    d = float(np.nanmax(np.abs(np.concatenate([ref["d1"][sl], ref["d2"][sl]]))))
    ok = (w <= v.w_max) and (d <= v.flap_max) and bool(ref["feasible"][sl].all())
    return ok, w, d, ref, ts


# ------------------------------------------------------------------- [P] Sec. V-B
def circular_trajectory(cfg, radius=3.0, speeds=None, modes=("coordinated",
                                                             "knife_edge", "rolling")):
    """[P] Table I / Figs. 6-7: max feasible speed on a 3 m circle for three yaw modes.

    The paper's prediction is an ORDERING, not a number: coordinated flight sustains
    the highest speed, then knife edge, and the rolling circle the lowest. That
    ordering is a strong structural test of the flatness transform, and it does not
    depend on the vehicle parameters this repo has to estimate.
    """
    speeds = np.arange(1.0, 16.01, 0.25) if speeds is None else np.asarray(speeds)
    out = {}
    for mode in modes:
        wmax, dmax, feas = [], [], []
        for sp in speeds:
            ok, w, d, _, _ = _feasible_on_circle(cfg, radius, sp, mode)
            wmax.append(w); dmax.append(d); feas.append(ok)
        feas = np.array(feas, bool)
        vmax = float(speeds[feas].max()) if feas.any() else float("nan")
        out[mode] = dict(speeds=speeds, w_peak=np.array(wmax), flap_peak=np.array(dmax),
                         feasible=feas, max_speed=vmax)
    out["_paper"] = "ordering: coordinated > knife_edge > rolling ([P] Sec. V-B)"
    return out


# ------------------------------------------------------------------- [P] Sec. V-A
def hover_to_hover(cfg, distance=6.0, psi_start=0.0, psi_end=0.0,
                   times=None, n=400):
    """[P] Eqs. 58-59 / Fig. 4: minimum feasible time for a 6 m hover-to-hover hop.

    Paper: the minimum feasible time is 2.0 s for psi_start = psi_end (coordinated),
    rising to about 3.0 s for the largest yaw rotations.
    """
    times = np.arange(0.6, 6.001, 0.05) if times is None else np.asarray(times)
    feas = TailsitterFeasibility(cfg)
    wp = np.array([[0.0, 0.0, -3.0], [distance, 0.0, -3.0]])
    yaw = np.array([psi_start, psi_end])
    tmin, rec = float("nan"), None
    for T in times:
        tp, ty = min_snap_trajectory(wp, np.array([0.0, T]), yaw=yaw)
        r = feas.evaluate(tp, ty, N=n)
        if r["feasible"]:
            ts = np.linspace(0.0, T, 600)
            V = np.array([tp(t, 1) for t in ts]); A = np.array([tp(t, 2) for t in ts])
            tmin = float(T)
            rec = dict(min_time=tmin,
                       max_speed=float(np.linalg.norm(V, axis=1).max()),
                       max_load=float(np.linalg.norm(A - np.array([0, 0, 9.81]),
                                                     axis=1).max() / 9.81),
                       w_util=r["w_util"], flap_util=r["flap_util"])
            break
    if rec is None:
        rec = dict(min_time=float("nan"), max_speed=float("nan"),
                   max_load=float("nan"), w_util=float("nan"), flap_util=float("nan"))
    rec["paper_min_time"] = 2.0 if abs(psi_start - psi_end) < 1e-9 else None
    return rec


def hover_to_hover_map(cfg, psis=None, distance=6.0):
    """[P] Fig. 4 contour: minimum feasible time over (psi_start, psi_end)."""
    psis = np.linspace(-3.0, 3.0, 7) if psis is None else np.asarray(psis)
    Z = np.zeros((len(psis), len(psis)))
    for i, pe in enumerate(psis):
        for j, ps in enumerate(psis):
            Z[i, j] = hover_to_hover(cfg, distance, ps, pe,
                                     times=np.arange(1.0, 5.01, 0.1), n=250)["min_time"]
    return psis, Z


# ------------------------------------------------------------------- [P] Fig. 10
def loop_speed_sweep(cfg, radius=1.6, speeds=None, alt=2.0, n=400):
    """[P] Fig. 10(a): peak flap deflection and rotor speed for a loop, versus speed.

    The paper's central observation is that feasibility is NOT monotonic: the loop is
    feasible at low speed, INFEASIBLE around 3 m/s (too slow to carry the loop, so the
    vehicle must pitch back down hard at the top and saturates the flaps), feasible
    again in a mid band, then infeasible at high speed as the motors run out.
    """
    speeds = np.arange(1.5, 7.01, 0.25) if speeds is None else np.asarray(speeds)
    flat = FlatTransform(cfg)
    v = cfg.vehicle
    z0 = -alt
    wpeak, dpeak, feas = [], [], []
    for sp in speeds:
        Om = sp / radius
        T = 2 * np.pi / Om

        def sigma(t, Om=Om):
            # vertical loop in the x-alt plane, flown at constant speed
            c, s = np.cos(Om * t), np.sin(Om * t)
            pos = np.array([radius * s, 0.0, z0 - radius * (1 - c)])
            vel = np.array([radius * Om * c, 0.0, -radius * Om * s])
            acc = np.array([-radius * Om ** 2 * s, 0.0, -radius * Om ** 2 * c])
            return pos, vel, acc, 0.0          # psi = 0: wing horizontal, pure pitch
        ts = np.linspace(0.0, T, n)
        ref = flat.reference(sigma, ts)
        sl = slice(5, -5)
        w = float(np.nanmax(np.maximum(ref["w1"][sl], ref["w2"][sl])))
        d = float(np.nanmax(np.abs(np.concatenate([ref["d1"][sl], ref["d2"][sl]]))))
        wpeak.append(w); dpeak.append(d)
        feas.append((w <= v.w_max) and (d <= v.flap_max) and bool(ref["feasible"][sl].all()))
    return dict(speeds=speeds, w_peak=np.array(wpeak), flap_peak=np.array(dpeak),
                feasible=np.array(feas, bool), w_max=v.w_max, flap_max=v.flap_max)


# ------------------------------------------------------------------- [G] Sec. V-D
#   published steady trim on a 3.5 m circle at 8.1 m/s
PAPER_TRIM_G = {
    "coordinated": dict(bank=63.0, rotor=1800.0, flap=38.0),
    "knife_edge":  dict(pitch=152.0, rotor=2050.0, flap=20.0, roll=14.0),
}


def trim_comparison(cfg, radius=3.5, speed=8.1, n=300):
    """[G] Sec. V-D: steady trim on a 3.5 m circle at 8.1 m/s (about 2.1 g).

    Returns the model's median bank/pitch, rotor speed and flap deflection for the
    coordinated and knife-edge cases, next to the values quoted in [G].
    """
    out = {}
    for mode in ("coordinated", "knife_edge"):
        _, _, _, ref, _ = _feasible_on_circle(cfg, radius, speed, mode, n=n)
        sl = slice(5, -5)
        eul = np.array([quat_to_euler_zxy(q) for q in ref["q"]])[sl]
        out[mode] = dict(
            roll=float(np.degrees(np.median(np.abs(eul[:, 1])))),
            pitch=float(np.degrees(np.median(eul[:, 2]))),
            rotor=float(np.median(np.maximum(ref["w1"], ref["w2"])[sl])),
            flap=float(np.degrees(np.median(np.abs(ref["d1"][sl])))),
            paper=PAPER_TRIM_G[mode],
        )
    out["_load_g"] = float(np.hypot(speed ** 2 / radius, 9.81) / 9.81)
    return out
