import json
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import folium


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


def evaluate_selection(df: pd.DataFrame, selected_ids: list[int], alpha: float = 0.4, dist_thresh: float = 120.0) -> float:
    weights = {int(r["node_id"]): 0.7 * float(r["risk_score"]) + 0.3 * float(r["pop_density"]) for _, r in df.iterrows()}
    coords = {int(r["node_id"]): (float(r["lat"]), float(r["lon"])) for _, r in df.iterrows()}

    score = -sum(weights[i] for i in selected_ids)
    for i, j in combinations(selected_ids, 2):
        d = haversine_km(coords[i][0], coords[i][1], coords[j][0], coords[j][1])
        if d < dist_thresh:
            score += alpha
    return round(score, 4)


def run_greedy(df: pd.DataFrame, k: int = 2) -> list[int]:
    tmp = df.copy()
    tmp["w"] = 0.7 * tmp["risk_score"] + 0.3 * tmp["pop_density"]
    return tmp.sort_values("w", ascending=False)["node_id"].head(k).astype(int).tolist()


def run_exact_bruteforce(df: pd.DataFrame, k: int = 2) -> tuple[list[int], float]:
    ids = df["node_id"].astype(int).tolist()
    best_comb, best_obj = None, float("inf")
    for comb in combinations(ids, k):
        obj = evaluate_selection(df, list(comb))
        if obj < best_obj:
            best_obj = obj
            best_comb = list(comb)
    return best_comb, best_obj


def build_map(df: pd.DataFrame, selected_ids: list[int], out_html: Path) -> None:
    center_lat = float(df["lat"].mean())
    center_lon = float(df["lon"].mean())
    m = folium.Map(location=[center_lat, center_lon], zoom_start=7, tiles="CartoDB positron")

    for _, row in df.iterrows():
        nid = int(row["node_id"])
        is_sel = nid in selected_ids
        popup_html = (
            f"<b>{row['station_name']}</b><br>"
            f"Basin: {row['sub_basin']}<br>"
            f"Risk Score: {row['risk_score']} ({row['risk_level']})<br>"
            f"Pop Density: {row['pop_density']}<br>"
            f"Status: <b>{'SELECTED (QAOA Sensor)' if is_sel else 'Candidate'}</b>"
        )
        folium.Marker(
            location=[float(row["lat"]), float(row["lon"])],
            popup=folium.Popup(popup_html, max_width=250),
            tooltip=f"{row['station_name']} ({'SELECTED' if is_sel else 'Candidate'})",
            icon=folium.Icon(color="green" if is_sel else "blue", icon="star" if is_sel else "info-sign"),
        ).add_to(m)

        if is_sel:
            folium.Circle(
                location=[float(row["lat"]), float(row["lon"])],
                radius=25000,
                color="green",
                fill=True,
                fill_opacity=0.12,
            ).add_to(m)

    out_html.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out_html))


if __name__ == "__main__":
    nodes_path = Path("data/processed/nodes_4_sample.csv")
    qaoa_path = Path("outputs/placement_results.json")
    out_csv = Path("outputs/comparison_summary.csv")
    out_html = Path("outputs/sensor_map.html")

    df = pd.read_csv(nodes_path)
    qaoa_res = json.loads(qaoa_path.read_text(encoding="utf-8"))
    k = int(qaoa_res.get("k_sensors", 2))

    qaoa_ids = [int(i) for i in qaoa_res["selected_node_ids"]]
    qaoa_obj = float(qaoa_res["qaoa_objective"])

    greedy_ids = run_greedy(df, k=k)
    greedy_obj = evaluate_selection(df, greedy_ids)

    exact_ids, exact_obj = run_exact_bruteforce(df, k=k)

    name_map = dict(zip(df["node_id"].astype(int), df["station_name"]))
    summary = pd.DataFrame([
        {
            "Method": "Greedy (Classical Baseline)",
            "Selected_IDs": str(greedy_ids),
            "Selected_Stations": ", ".join(name_map[i] for i in greedy_ids),
            "Objective_Score": greedy_obj,
        },
        {
            "Method": "Exact Brute-Force",
            "Selected_IDs": str(exact_ids),
            "Selected_Stations": ", ".join(name_map[i] for i in exact_ids),
            "Objective_Score": exact_obj,
        },
        {
            "Method": "QAOA (Quantum)",
            "Selected_IDs": str(qaoa_ids),
            "Selected_Stations": ", ".join(name_map[i] for i in qaoa_ids),
            "Objective_Score": qaoa_obj,
        },
    ])

    summary.to_csv(out_csv, index=False)
    print("\n=== CLASSICAL vs QUANTUM COMPARISON ===")
    print(summary.to_string(index=False))

    build_map(df, qaoa_ids, out_html)
    print(f"\nSaved comparison CSV: {out_csv}")
    print(f"Saved Folium map:     {out_html}")