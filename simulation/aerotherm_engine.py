"""
AeroTherm simplified engineering simulation.

A lumped wall model plus cooling-flow analysis, written in pure Python
(no third-party packages), so the same file runs in the browser through
Pyodide and on a laptop.

Every output is a model result driven by ASSUMED parameters.
This is a simplified engineering simulation model, not experimental data.
"""

DT = 1.0  # s, fixed Euler step

DEFAULTS = {
    "q_peak": 0.8e6,          # W/m^2 heat flux at 100% engine load (assumed)
    "area": 0.037,            # m^2 heated area (assumed)
    "wall_mass": 5.0,         # kg (assumed)
    "wall_cp": 500.0,         # J/(kg K) (assumed)
    "eps": 0.2,               # heat exchange effectiveness (assumed)
    "t_limit": 1000.0,        # K, wall temperature limit
    "critical_margin": 50.0,  # K, critical threshold = t_limit + margin
}

COOLANTS = {
    "Hydrogen": {"cp": 14000.0, "t_in": 150.0, "mdot_max": 0.015},  # 15 g/s
    "Standard": {"cp": 1005.0, "t_in": 300.0, "mdot_max": 0.150},   # 150 g/s
    "Hybrid": {"cp": 1005.0, "t_in": 300.0, "mdot_max": 0.150},     # 150 g/s
}

BASE = {"t_prev": 700.0, "t_cur": 720.0, "sample_interval": 1.0, "horizon": 60}

EXPERIMENTS = [
    {"id": "E1", "name": "Hydrogen, 80% load, no cooling", "engine": "Hydrogen", "load_pct": 80, "cooling_pct": 0},
    {"id": "E2", "name": "Hydrogen, 80% load, 50% of max flow", "engine": "Hydrogen", "load_pct": 80, "cooling_pct": 50},
    {"id": "E3", "name": "Hydrogen, 80% load, 70% of max flow", "engine": "Hydrogen", "load_pct": 80, "cooling_pct": 70},
    {"id": "E4", "name": "Hydrogen, 100% load, 70% of max flow", "engine": "Hydrogen", "load_pct": 100, "cooling_pct": 70},
    {"id": "E5", "name": "Standard, 60% load, 100% of max flow", "engine": "Standard", "load_pct": 60, "cooling_pct": 100},
    {"id": "E6", "name": "Standard, 80% load, 100% of max flow", "engine": "Standard", "load_pct": 80, "cooling_pct": 100},
    {"id": "E7", "name": "Hydrogen, 80% load, sensor fault", "engine": "Hydrogen", "load_pct": 80, "cooling_pct": 0, "sensor_fault": True},
]


def heat_input(load_pct, p=DEFAULTS):
    """Q_in in W = q_peak * load * area."""
    return p["q_peak"] * (load_pct / 100.0) * p["area"]


def heat_capacity(p=DEFAULTS):
    """C in J/K = wall_mass * wall_cp."""
    return p["wall_mass"] * p["wall_cp"]


def required_flow(q_in, cp, t_in, p=DEFAULTS):
    """Flow in kg/s that holds the wall at t_limit in steady state."""
    return q_in / (p["eps"] * cp * (p["t_limit"] - t_in))


def simulate(t0, q_in, mdot, cp, t_in, horizon, p=DEFAULTS):
    """Euler steps of 1 s. Returns wall temperatures [K] for t = 0..horizon."""
    c = heat_capacity(p)
    temps = [t0]
    for _ in range(int(horizon)):
        t = temps[-1]
        q_cool = p["eps"] * mdot * cp * (t - t_in)
        temps.append(t + (q_in - q_cool) * DT / c)
    return temps


def time_to_limit(temps, t_limit):
    """First second with T >= t_limit, or None (read as 'never' within the horizon)."""
    for i, t in enumerate(temps):
        if t >= t_limit:
            return i
    return None


def risk_level(t_peak, p=DEFAULTS):
    """green below 0.9*limit, yellow from 0.9*limit up to limit, red at or above limit."""
    if t_peak >= p["t_limit"]:
        return "red"
    if t_peak >= 0.9 * p["t_limit"]:
        return "yellow"
    return "green"


def scenario(t0, q_in, mdot, cp, t_in, horizon, p=DEFAULTS):
    temps = simulate(t0, q_in, mdot, cp, t_in, horizon, p)
    peak = max(temps)
    rate = [(temps[i + 1] - temps[i]) / DT for i in range(len(temps) - 1)]
    t_steady = t_in + q_in / (p["eps"] * mdot * cp) if mdot > 0 else None
    return {
        "mdot_gps": mdot * 1000.0,
        "temps": temps,
        "rate": rate,
        "t_end": temps[-1],
        "t_peak": peak,
        "t_to_limit": time_to_limit(temps, p["t_limit"]),
        "t_steady": t_steady,
        "risk": risk_level(peak, p),
    }


def run_case(inp):
    p = {**DEFAULTS, **inp.get("assumptions", {})}
    engine = inp.get("engine", "Hydrogen")
    coolant = COOLANTS[engine]
    cp = float(inp.get("cp", coolant["cp"]))
    t_in = float(inp.get("t_coolant_in", coolant["t_in"]))
    mdot_max = float(inp.get("mdot_max", coolant["mdot_max"]))
    horizon = int(inp.get("horizon", 60))
    t_prev = float(inp["t_prev"])
    t_cur = float(inp["t_cur"])
    interval = float(inp.get("sample_interval", DT))
    load = float(inp["load_pct"])
    cooling_pct = float(inp["cooling_pct"])
    fault = bool(inp.get("sensor_fault", False))

    q_in = heat_input(load, p)
    mdot_req = required_flow(q_in, cp, t_in, p)
    mdot_rec = min(mdot_req, mdot_max)
    req_pct = mdot_req / mdot_max * 100.0
    critical = p["t_limit"] + p["critical_margin"]

    def sc(mdot):
        return scenario(t_cur, q_in, mdot, cp, t_in, horizon, p)

    current_raw = sc(cooling_pct / 100.0 * mdot_max)
    fail_safe = fault or current_raw["t_peak"] >= critical
    current = sc(mdot_max) if fail_safe else current_raw

    return {
        "engine": engine,
        "dTdt": (t_cur - t_prev) / interval,
        "q_in_W": q_in,
        "heat_capacity_J_per_K": heat_capacity(p),
        "mdot_req_gps": mdot_req * 1000.0,
        "req_pct": req_pct,
        "insufficient": req_pct > 100.0,
        "mdot_rec_gps": mdot_rec * 1000.0,
        "rec_capped": mdot_req > mdot_max,
        "current_below_required": cooling_pct < req_pct,
        "t_limit": p["t_limit"],
        "critical": critical,
        "horizon": horizon,
        "fail_safe": fail_safe,
        "cooling_effective_pct": 100.0 if fail_safe else cooling_pct,
        "scenarios": {
            "no_cooling": sc(0.0),
            "recommended": sc(mdot_rec),
            "half_recommended": sc(0.5 * mdot_rec),
            "current_raw": current_raw,
            "current": current,
        },
    }


def sweep_required_vs_load(engine="Hydrogen", step=10, p=DEFAULTS):
    coolant = COOLANTS[engine]
    rows = []
    for load in range(0, 101, step):
        req = required_flow(heat_input(load, p), coolant["cp"], coolant["t_in"], p)
        rows.append({"load_pct": load, "req_pct": req / coolant["mdot_max"] * 100.0})
    return rows


def sweep_peak_vs_cooling(engine="Hydrogen", load_pct=80.0, t_cur=720.0, horizon=60, step=10, p=DEFAULTS):
    coolant = COOLANTS[engine]
    q_in = heat_input(load_pct, p)
    rows = []
    for c in range(0, 101, step):
        mdot = c / 100.0 * coolant["mdot_max"]
        temps = simulate(t_cur, q_in, mdot, coolant["cp"], coolant["t_in"], horizon, p)
        rows.append({
            "cooling_pct": c,
            "t_peak": max(temps),
            "t_to_limit": time_to_limit(temps, p["t_limit"]),
        })
    return rows


def run_experiments(base=None):
    base = {**BASE, **(base or {})}
    rows = []
    for e in EXPERIMENTS:
        r = run_case({**base, **e})
        raw = r["scenarios"]["current_raw"]
        rows.append({
            "id": e["id"],
            "name": e["name"],
            "req_pct": r["req_pct"],
            "t_peak": raw["t_peak"],
            "t_to_limit": raw["t_to_limit"],
            "t_steady": raw["t_steady"],
            "risk": raw["risk"],
            "fail_safe": r["fail_safe"],
        })
    return rows


if __name__ == "__main__":
    for row in run_experiments():
        print(row)
