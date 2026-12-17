import json
from pathlib import Path
import numpy as np
import pandas as pd
from qiskit.primitives import StatevectorSampler
from qiskit_algorithms import QAOA, NumPyMinimumEigensolver
from qiskit_algorithms.optimizers import COBYLA
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * radius_km * np.arcsin(np.sqrt(a))


def build_sensor_qubo(
    df: pd.DataFrame,
    k_sensors: int = 2,
    min_dist_km: float = 120.0,
    alpha: float = 0.4,
    penalty: float = 3.0,
) -> tuple[QuadraticProgram, float]:
    n = len(df)
    qp = QuadraticProgram("Krishna_Godavari_Sensor_Placement")

    for i in range(n):
        qp.binary_var(name=f"x_{i}")

    weights = 0.7 * df["risk_score"].values + 0.3 * df["pop_density"].values
    linear = {f"x_{i}": -float(weights[i]) for i in range(n)}

    quadratic = {}
    for i in range(n):
        for j in range(i + 1, n):
            dist = haversine_km(
                df.loc[i, "lat"], df.loc[i, "lon"], df.loc[j, "lat"], df.loc[j, "lon"]
            )
            if dist < min_dist_km:
                quadratic[(f"x_{i}", f"x_{j}")] = alpha

    qp.minimize(linear=linear, quadratic=quadratic)
    qp.linear_constraint(
        linear={f"x_{i}": 1 for i in range(n)},
        sense="==",
        rhs=k_sensors,
        name="exact_k_sensors",
    )
    return qp, penalty


def solve_qaoa(df: pd.DataFrame, k_sensors: int = 2, reps: int = 2, seed: int = 42) -> dict:
    np.random.seed(seed)
    qp, penalty = build_sensor_qubo(df, k_sensors=k_sensors)

    exact_solver = MinimumEigenOptimizer(NumPyMinimumEigensolver(), penalty=penalty)
    exact_res = exact_solver.solve(qp)

    sampler = StatevectorSampler()
    qaoa = QAOA(sampler=sampler, optimizer=COBYLA(maxiter=150), reps=reps)
    qaoa_solver = MinimumEigenOptimizer(qaoa, penalty=penalty)
    qaoa_res = qaoa_solver.solve(qp)

    selected_idx = [i for i, val in enumerate(qaoa_res.x) if round(val) == 1]
    selected_stations = df.iloc[selected_idx]["station_name"].tolist()

    return {
        "k_sensors": k_sensors,
        "reps": reps,
        "qaoa_bitstring": [int(round(v)) for v in qaoa_res.x],
        "qaoa_objective": float(qaoa_res.fval),
        "exact_bitstring": [int(round(v)) for v in exact_res.x],
        "exact_objective": float(exact_res.fval),
        "matches_exact": [int(round(v)) for v in qaoa_res.x] == [int(round(v)) for v in exact_res.x],
        "selected_node_ids": selected_idx,
        "selected_stations": selected_stations,
    }


def load_or_default_nodes(csv_path: Path) -> pd.DataFrame:
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return pd.DataFrame([
        {"node_id": 0, "station_name": "Vijayawada (Prakasam Barrage)", "sub_basin": "Krishna",  "lat": 16.5062, "lon": 80.6050, "pop_density": 0.95, "risk_score": 0.92, "risk_level": "High"},
        {"node_id": 1, "station_name": "Nagarjuna Sagar",               "sub_basin": "Krishna",  "lat": 16.5760, "lon": 79.3124, "pop_density": 0.45, "risk_score": 0.58, "risk_level": "Medium"},
        {"node_id": 2, "station_name": "Rajahmundry (Dowleswaram)",     "sub_basin": "Godavari", "lat": 16.9333, "lon": 81.7833, "pop_density": 0.88, "risk_score": 0.89, "risk_level": "High"},
        {"node_id": 3, "station_name": "Bhadrachalam",                  "sub_basin": "Godavari", "lat": 17.6688, "lon": 80.8936, "pop_density": 0.65, "risk_score": 0.74, "risk_level": "High"},
    ])
if __name__ == "__main__":
    data_file = Path("data/processed/nodes_4_sample.csv")
    out_file = Path("outputs/placement_results.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    nodes_df = load_or_default_nodes(data_file)
    result = solve_qaoa(nodes_df, k_sensors=2, reps=2)
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))