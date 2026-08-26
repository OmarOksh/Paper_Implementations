"""
Validation against PUBLISHED numbers from the target papers.

  [P] Tal, Ryou & Karaman, IEEE T-RO 39(6), 2023  (aerobatic trajectory generation)
  [G] Tal & Karaman, Global Trajectory-tracking Control for a Tailsitter Flying Wing

Unlike tests/test_phase1..3.py -- which check internal consistency (identities,
continuity, tracking) -- these compare against values someone else measured and
printed. Where a check is loose, the tolerance encodes what the repo can honestly
claim given that several vehicle parameters are unpublished and estimated.

Run:  python tests/test_validation.py
"""
import numpy as np
from tailsitter.config import load_config
from tailsitter.validation import (circular_trajectory, hover_to_hover,
                                   loop_speed_sweep, trim_comparison)

cfg = load_config()


def ok(name, cond, extra=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name:54s} {extra}")
    return bool(cond)


def test_circle_ordering():
    print("V0  [P] Sec. V-B: yaw-mode ordering on a 3 m circle")
    r = circular_trajectory(cfg, radius=3.0, speeds=np.arange(1.0, 16.01, 0.5))
    c, k, ro = (r[m]["max_speed"] for m in ("coordinated", "knife_edge", "rolling"))
    print(f"     max feasible speed  coordinated {c:.2f} | knife-edge {k:.2f} | rolling {ro:.2f} m/s")
    return ok("coordinated > knife-edge > rolling (paper's prediction)",
              c > k > ro, f"{c:.1f} > {k:.1f} > {ro:.1f}")


def test_hover_to_hover():
    print("V1  [P] Eqs. 58-59 / Fig. 4: 6 m hover-to-hover minimum feasible time")
    r = hover_to_hover(cfg, distance=6.0, psi_start=0.0, psi_end=0.0)
    print(f"     mine: t_min {r['min_time']:.2f} s, max speed {r['max_speed']:.2f} m/s, "
          f"max load {r['max_load']:.2f} g")
    print(f"     paper: t_min 2.0 s, max speed 7.6 m/s, max load 3.1 g")
    r1 = ok("minimum feasible time within 25% of 2.0 s",
            abs(r["min_time"] - 2.0) / 2.0 < 0.25, f"{r['min_time']:.2f} s")
    r2 = ok("max speed within 20% of 7.6 m/s",
            abs(r["max_speed"] - 7.6) / 7.6 < 0.20, f"{r['max_speed']:.2f} m/s")
    return r1 and r2


def test_yaw_costs_time():
    print("V2  [P] Fig. 4: yaw rotation makes the same hop take longer")
    a = hover_to_hover(cfg, psi_start=0.0, psi_end=0.0)["min_time"]
    b = hover_to_hover(cfg, psi_start=0.0, psi_end=np.pi)["min_time"]
    print(f"     psi 0->0 : {a:.2f} s     psi 0->pi : {b:.2f} s")
    return ok("yawing hop is not faster than the coordinated one", b >= a - 1e-9)


def test_loop_non_monotonic():
    print("V3  [P] Fig. 10: loop feasibility is NON-monotonic in speed")
    r = loop_speed_sweep(cfg)
    trans = int(np.sum(np.diff(r["feasible"].astype(int)) != 0))
    bands = []
    f = r["feasible"]
    i = 0
    while i < len(f):
        j = i
        while j + 1 < len(f) and f[j + 1] == f[i]:
            j += 1
        bands.append((r["speeds"][i], r["speeds"][j], bool(f[i])))
        i = j + 1
    for lo, hi, good in bands:
        print(f"     {lo:4.2f}-{hi:4.2f} m/s : {'feasible' if good else 'INFEASIBLE'}")
    return ok("more than one feasibility transition (matches the paper)", trans >= 3,
              f"{trans} transitions")


def test_trim_against_G():
    print("V4  [G] Sec. V-D: steady trim, 3.5 m circle at 8.1 m/s")
    r = trim_comparison(cfg)
    print(f"     load {r['_load_g']:.2f} g (paper 2.1 g)")
    c, k = r["coordinated"], r["knife_edge"]
    print(f"     coordinated: bank {c['roll']:5.1f} deg (paper 63) | "
          f"rotor {c['rotor']:6.0f} (paper 1800) | flap {c['flap']:5.1f} deg (paper 38)")
    print(f"     knife-edge : pitch {k['pitch']:5.1f} deg (paper 152) | "
          f"rotor {k['rotor']:6.0f} (paper >2000) | flap {k['flap']:5.1f} deg (paper 20)")
    r1 = ok("coordinated bank within 5 deg of 63 deg", abs(c["roll"] - 63) < 5,
            f"{c['roll']:.1f} deg")
    r2 = ok("knife-edge rotor above 2000 rad/s", k["rotor"] > 2000, f"{k['rotor']:.0f}")
    r3 = ok("load matches 2.1 g within 10%", abs(r["_load_g"] - 2.1) / 2.1 < 0.10,
            f"{r['_load_g']:.2f} g")
    # NOTE: flap trim is deliberately NOT asserted -- see README. The paper neglects
    # the wing pitching moment due to freestream velocity, so the model needs far less
    # flap in coordinated flight than the real vehicle used (6 deg vs 38 deg).
    return r1 and r2 and r3


if __name__ == "__main__":
    print("=" * 78)
    res = [test_circle_ordering(), test_hover_to_hover(), test_yaw_costs_time(),
           test_loop_non_monotonic(), test_trim_against_G()]
    print("=" * 78)
    print("ALL VALIDATION CHECKS PASS" if all(res) else "SOME CHECKS FAILED")
