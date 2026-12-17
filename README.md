# Floodguard-Quantum

AI-based flood forecasting and quantum optimization (QAOA) for optimal sensor placement in the Krishna-Godavari river basin.

## Overview
- **Flood Forecasting:** Data collection, preprocessing, and machine learning flood risk prediction.
- **Sensor Optimization:** QUBO formulation and Qiskit QAOA simulation to select optimal sensor locations.
- **Visualization & Reporting:** Spatial mapping and project documentation.

## Repository Structure
- `data/` — Datasets and preprocessed inputs
- `src/` — Flood prediction, optimization, and Qiskit QAOA scripts
- `docs/` — Project notes, concept sheet, and report references


## Project Structure
```text
Floodguard-Quantum/
├── data/
│   └── processed/
│       └── nodes_4_sample.csv          # Normalized candidate nodes (Krishna + Godavari)
├── src/
│   ├── preprocess.py                   # Basin unification, baseline normalization & ±50m spike filter
│   ├── qubo_qaoa.py                    # QUBO formulation & Qiskit QAOA solver
│   └── compare_and_map.py              # Classical benchmarks (Greedy/Exact) & Folium map
├── outputs/
│   ├── placement_results.json          # QAOA vs Exact optimal result
│   ├── comparison_summary.csv          # Method comparison table
│   └── sensor_map.html                 # Interactive sensor placement map
├── docs/
└── requirements.txt
