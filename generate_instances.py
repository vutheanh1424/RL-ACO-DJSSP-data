"""Generates the 110 input instances. Needs only NumPy.

    python generate_instances.py           writes instances.json, instances_overview.csv, instances/*.txt
    python generate_instances.py --check   regenerates in memory and compares with instances.json

No real factory data is used. Every value comes from the seeds and ranges below."""
import csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- Ta01-Ta20
# (time seed, routing seed, lower bound used for RPD). Random 15x15 instances in Taillard's style,
# NOT the published ones. The bounds are fixed constants and were not computed from these matrices.
TA = [(873654221, 379008056, 1005), (379008056, 873654221, 998), (1234567890, 2345678901, 966),
      (2345678901, 1234567890, 946), (998754321, 123456789, 975), (123456789, 998754321, 987),
      (555444333, 111222333, 978), (111222333, 555444333, 985), (777888999, 333222111, 979),
      (333222111, 777888999, 967), (246813579, 135792468, 988), (135792468, 246813579, 976),
      (987654321, 123456789, 990), (123456789, 987654321, 958), (456789012, 789012345, 969),
      (789012345, 456789012, 977), (112233445, 998877665, 974), (998877665, 112233445, 983),
      (665544332, 223344556, 971), (223344556, 665544332, 984)]

# ---------------------------------------------------------------- E1-E3
# jobs range, share of rush jobs, machines as (name, shortest time, longest time, setup time)
FAMILY = {
    "E1": ((12, 20), .15, [("CNC_Mill_1", 45, 180, 15), ("CNC_Mill_2", 45, 180, 15), ("Lathe_1", 30, 120, 10),
                           ("Lathe_2", 30, 120, 10), ("Grinder", 20, 90, 20), ("Welder", 60, 240, 30),
                           ("HeatTreat", 120, 480, 60), ("PaintBooth", 30, 90, 20), ("CMM_Inspect", 15, 45, 5),
                           ("Assembly", 30, 120, 15)]),
    "E2": ((18, 28), .30, [("SMT_Line_1", 10, 40, 5), ("SMT_Line_2", 10, 40, 5), ("ReflowOven_1", 15, 30, 10),
                           ("ReflowOven_2", 15, 30, 10), ("AOI_1", 5, 20, 3), ("AOI_2", 5, 20, 3), ("XRay", 10, 25, 5),
                           ("ICT_Test", 15, 45, 5), ("FuncTest", 20, 60, 10), ("Rework", 30, 90, 15),
                           ("Labeling", 5, 15, 2), ("Packaging", 10, 25, 5)]),
    "E3": ((20, 30), .20, [("Press_1", 20, 80, 20), ("Press_2", 20, 80, 20), ("Injection_1", 15, 60, 30),
                           ("Injection_2", 15, 60, 30), ("CNC_1", 30, 120, 15), ("CNC_2", 30, 120, 15),
                           ("CNC_3", 30, 120, 15), ("Surface_Treat", 60, 180, 30), ("QC_1", 10, 30, 5),
                           ("QC_2", 10, 30, 5), ("Assembly_1", 20, 90, 10), ("Assembly_2", 20, 90, 10),
                           ("Packaging_1", 10, 30, 5), ("Packaging_2", 10, 30, 5), ("Shipping_Dock", 5, 20, 3)])}
LEVEL = {"easy": (.7, .8), "medium": (1., 1.), "hard": (1.3, 1.4)}      # scale of jobs, of time spread


def loads(P, M):
    load = np.zeros(P.shape[1])
    np.add.at(load, M.ravel(), P.ravel().astype(float))
    return load


def simple_bound(P, M):
    """Valid lower bound on the makespan: busiest machine or longest job."""
    return max(loads(P, M).max(), P.sum(1, dtype=float).max())


def record(name, family, level, P, M, lb):
    return dict(name=name, family=family, difficulty=level, n_jobs=P.shape[0], n_machines=P.shape[1],
                lower_bound_used=float(lb), machines=M.tolist(),
                times=[[round(float(x), 4) for x in r] for r in P])


def make_ta(i):
    t_seed, r_seed, lb = TA[i]
    P = np.random.default_rng(t_seed).integers(1, 100, size=(15, 15)).astype(np.float32)
    rng = np.random.default_rng(r_seed)
    M = np.zeros((15, 15), np.int32)
    for j in range(15):
        p = np.arange(15, dtype=np.int32); rng.shuffle(p); M[j] = p
    return record(f"Ta{i + 1:02d}", "Ta", "-", P, M, lb)


def make_factory(rng, family, level, idx):
    (j_lo, j_hi), rush, machines = FAMILY[family]
    jobs_scale, spread = LEVEL[level]
    m = len(machines)
    n = max(5, int(int(rng.integers(j_lo, j_hi)) * jobs_scale))
    P = np.zeros((n, m), np.float32)
    for j in range(n):
        is_rush = rng.random() < rush
        for k, (_, lo, hi, setup) in enumerate(machines):
            mid, half = (lo + hi) / 2, (hi - lo) / 2 * spread
            t = float(rng.uniform(max(1, mid - half), mid + half)) + setup
            P[j, k] = max(1.0, t * .75 if is_rush else t)               # rush jobs: 25 % shorter
    M = np.zeros((n, m), np.int32)
    for j in range(n):                                                  # routing: a few random swaps
        r = np.arange(m, dtype=np.int32)
        for _ in range(int(rng.integers(1, max(2, m // 3)))):
            a, b = rng.integers(0, m, size=2)
            r[a], r[b] = r[b], r[a]
        M[j] = r
    return record(f"{family}_{level}_{idx:02d}", family, level, P, M, int(simple_bound(P, M) * .85))


def generate():
    out = [make_ta(i) for i in range(len(TA))]
    seed = 42
    for family in FAMILY:
        for level in LEVEL:
            rng = np.random.default_rng(seed)                           # seeds 42, 112, 182, ..., 602
            out += [make_factory(rng, family, level, i) for i in range(10)]
            seed += 70
    return out


def main():
    data = generate()
    if "--check" in sys.argv:
        old = json.loads((HERE / "instances.json").read_text())
        same = sum(a == b for a, b in zip(data, old))
        print(f"{same} of {len(old)} instances identical")
        sys.exit(same != len(old) or len(data) != len(old))
    (HERE / "instances.json").write_text(json.dumps(data))
    (HERE / "instances").mkdir(exist_ok=True)
    with open(HERE / "instances_overview.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("instance family difficulty jobs machines lower_bound_used simple_bound min_time max_time".split())
        for d in data:
            P, M = np.array(d["times"]), np.array(d["machines"])
            w.writerow([d["name"], d["family"], d["difficulty"], *P.shape, d["lower_bound_used"],
                        round(simple_bound(P, M), 1), P.min().round(1), P.max().round(1)])
            lines = [f"{P.shape[0]} {P.shape[1]}"] + [" ".join(f"{a} {b:.10g}" for a, b in zip(q, p)) for q, p in zip(M, d["times"])]
            (HERE / "instances" / f"{d['name']}.txt").write_text("\n".join(lines) + "\n")
    print(len(data), "instances written")


if __name__ == "__main__":
    main()
