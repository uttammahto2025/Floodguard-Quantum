# Floodguard-Quantum

Quantum optimization (QAOA) for optimal flood monitoring sensor placement across the **Krishna** and **Godavari** river basins.

## Overview

Flood monitoring networks need sensors placed where water-level variations and geographic coverage matter most. **Floodguard-Quantum** models sensor selection as a combinatorial optimization problem using **QUBO** and **Qiskit QAOA**, benchmarks quantum results against classical baselines, and visualizes candidate vs. selected stations on an interactive map.

## Pipeline & Methodology

1. **Data Preprocessing (`src/preprocess.py`)**
   - Combines cleaned station records from both the **Godavari** and **Krishna** basins and unifies telemetry and manual water-level readings.
   - Applies station-wise median baseline normalization (`water_level_m - median`) along with a `±50 m` spike filter so stations with higher baseline water levels are represented fairly.
   - Outputs normalized candidate nodes to `data/processed/nodes_4_sample.csv` (`SUNKESULA`, `Dommeru`, `Gokavaram_1`, and `P Gannavaram`).

2. **Quantum Optimization (`src/qubo_qaoa.py`)**
   - Formulates the `K = 2` sensor selection problem as a QUBO incorporating station weights and spatial distance separation.
   - Solves using Qiskit QAOA and compares against the exact mathematical optimum, saving results to `output/placement_results.json`.

3. **Classical Comparison & Spatial Mapping (`src/compare_and_map.py`)**
   - Benchmarks QAOA against **Greedy** and **Exact Brute-Force** baselines and exports `output/comparison_summary.csv`.
   - Generates an interactive **Folium** map (`output/sensor_map.html`) highlighting candidate stations and selected sensor locations.

## Current Results (`K = 2` Sensors)

| Method | Selected Stations | Objective Score |
| :--- | :--- | :--- |
| Greedy (Classical Baseline) | Dommeru, SUNKESULA | `-1.708` |
| Exact Brute-Force | SUNKESULA, Dommeru | `-1.708` |
| QAOA (Quantum) | SUNKESULA, Dommeru | `-1.708` |

- **Selected Sensors:** `SUNKESULA` (Krishna basin) and `Dommeru` (Godavari basin)
- **Validation:** QAOA matches both Exact Brute-Force and Greedy with an objective score of `-1.708`.

## Repository Structure

```text
Floodguard-Quantum/
├── data/
│   └── processed/
│       └── nodes_4_sample.csv
├── docs/
├── output/
│   ├── comparison_summary.csv
│   ├── placement_results.json
│   └── sensor_map.html
├── src/
│   ├── compare_and_map.py
│   ├── preprocess.py
│   └── qubo_qaoa.py
├── README.md
└── requirements.txt

## Project & Team

- **Project ID:** QAIC-P-0233 (Use Case: UC-067)
- **Institution:** Aditya University (II Year B.Tech CSE – Data Science)
- **Mentor:** Divya Lalita Sri
- **Team Members:**
  - Uttam Mahto (`25B11DS590`) — Team Lead, QUBO/QAOA Modeling & Repo Integration
  - Shaik Ashifa (`25B11DS517`) — Dataset Collection & Preprocessing
  - C. Lakshmi Shankar (`25B11DS098`) — Analysis & Modeling Support
  - Thandra Lavanya (`25B11DS574`) — Classical Benchmarks, Visualizations & Presentations
