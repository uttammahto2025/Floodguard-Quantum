from pathlib import Path
import numpy as np
import pandas as pd

WATER_COLS = [
    "River Water Level Telemetry Hourly (meter)",
    "River Water Level Manual Hourly (meter)",
]


def _pick_first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def _extract_water_level(df: pd.DataFrame) -> pd.Series:
    for col in WATER_COLS:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            if s.notna().any():
                return s
    raise KeyError("No valid water-level column found in dataset.")


def _load_cleaned_basin(file_path: Path | None, basin_label: str) -> pd.DataFrame:
    if file_path is None:
        return pd.DataFrame()

    df = pd.read_csv(file_path).drop_duplicates()
    df["water_level_m"] = _extract_water_level(df)
    df = df.dropna(subset=["Station", "Latitude", "Longitude", "water_level_m"])
    df = df[np.isfinite(df["water_level_m"])].copy()

    df["Station"] = df["Station"].astype(str).str.strip()
    df["sub_basin"] = basin_label

    # Station-wise baseline normalization:
    # Har station ka median baseline nikal kar usse deviation (water_level - median) check karte hain.
    # Isse SUNKESULA (~290 m) jaise high-baseline stations bhi exclude nahi hote aur extreme spikes filter ho jaate hain.
    cleaned_parts = []
    for _, grp in df.groupby("Station"):
        med = grp["water_level_m"].median()
        grp = grp.copy()
        grp["wl_above_median"] = grp["water_level_m"] - med
        # Sensor glitch spikes (>50 m jump from station's own median) hata do
        grp = grp[grp["wl_above_median"].abs() <= 50.0]
        if not grp.empty:
            cleaned_parts.append(grp)

    if not cleaned_parts:
        return pd.DataFrame()
    return pd.concat(cleaned_parts, ignore_index=True)


def build_clean_nodes(processed_dir: Path, out_csv: Path, top_n: int = 4) -> pd.DataFrame:
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    godavari_file = _pick_first_existing([
        processed_dir / "cleaned_godavari_data.csv",
        processed_dir / "cleaned_godavari_data (1)-final.csv",
    ])
    krishna_file = _pick_first_existing([
        processed_dir / "cleaned_krishna_data.csv",
        processed_dir / "cleaned_krishna_data (3)-final.csv",
    ])

    g_df = _load_cleaned_basin(godavari_file, "Godavari")
    k_df = _load_cleaned_basin(krishna_file, "Krishna")
    combined = pd.concat([g_df, k_df], ignore_index=True)

    if combined.empty:
        raise ValueError("Dono cleaned datasets empty hain ya paths sahi nahi mile.")

    agg = (
        combined.groupby(["Station", "sub_basin"], as_index=False)
        .agg(
            lat=("Latitude", "median"),
            lon=("Longitude", "median"),
            p95_rise=("wl_above_median", lambda s: np.percentile(s, 95)),
            max_wl=("water_level_m", "max"),
            records=("water_level_m", "count"),
        )
    )

    # Ensure dono basins (Krishna aur Godavari) se at least 1 station zaroor aaye
    picked = []
    for basin in ["Krishna", "Godavari"]:
        sub = agg[agg["sub_basin"] == basin].sort_values("p95_rise", ascending=False)
        if not sub.empty:
            picked.append(sub.iloc[[0]])

    already = [p["Station"].iloc[0] for p in picked]
    remaining = agg[~agg["Station"].isin(already)].sort_values("p95_rise", ascending=False)
    need = max(0, top_n - sum(len(p) for p in picked))
    if need > 0 and not remaining.empty:
        picked.append(remaining.head(need))

    nodes_src = pd.concat(picked, ignore_index=True).head(top_n).reset_index(drop=True)

    # Normalize risk_score (0.40 to 0.95) using p95_rise (relative surge above station median)
    r_min, r_max = nodes_src["p95_rise"].min(), nodes_src["p95_rise"].max()
    if r_max > r_min:
        risk_scores = 0.40 + 0.55 * ((nodes_src["p95_rise"] - r_min) / (r_max - r_min))
    else:
        risk_scores = np.full(len(nodes_src), 0.75)

    nodes_df = pd.DataFrame({
        "node_id": range(len(nodes_src)),
        "station_name": nodes_src["Station"],
        "sub_basin": nodes_src["sub_basin"],
        "lat": nodes_src["lat"].round(6),
        "lon": nodes_src["lon"].round(6),
        "pop_density": np.linspace(0.90, 0.55, len(nodes_src)).round(2),
        "risk_score": np.round(risk_scores, 2),
    })
    nodes_df["risk_level"] = pd.cut(
        nodes_df["risk_score"],
        bins=[-0.01, 0.45, 0.72, 1.01],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    nodes_df.to_csv(out_csv, index=False)
    return nodes_df


if __name__ == "__main__":
    proc_dir = Path("data/processed")
    out_file = proc_dir / "nodes_4_sample.csv"
    df_out = build_clean_nodes(proc_dir, out_file, top_n=4)
    print(df_out.to_string(index=False))