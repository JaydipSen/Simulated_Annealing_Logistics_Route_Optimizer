# Logistics Route Optimizer — Simulated Annealing (CVRP)

A Streamlit educational application that applies **Simulated Annealing (SA)** to the Capacitated Vehicle Routing Problem (CVRP), a practical model for last-mile delivery, distribution, and field-service routing.

## Features
- Generate synthetic customer locations and demands, or upload a CSV.
- Configure depot coordinates, homogeneous vehicle capacity, fleet size, and fixed cost per used vehicle.
- Run a simulated annealing search with configurable iteration count, initial temperature, and cooling factor.
- Capacity-feasible initial solution using first-fit decreasing.
- Three neighbourhood operators: relocate, inter-route swap, and intra-route segment reversal (2-opt-style).
- Interactive route map, route-level distance/load/utilization, convergence curve, temperature trace, and CSV exports.
- Reproducible runs through a random seed.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Input CSV
Required columns: `x`, `y`, `demand`. Optional column: `customer` (otherwise labels C1, C2, ... are created).

Example:
```csv
customer,x,y,demand
C1,12,18,5
C2,44,31,7
C3,70,65,4
```
Demands must be positive whole numbers. Coordinates are numeric planar coordinates; distances are Euclidean coordinate units.

## Mathematical model
Let node 0 be the depot and customers be nodes 1..n. Let d_ij be the Euclidean distance. A route starts and ends at the depot. Every customer is served exactly once, and the sum of demands assigned to a vehicle cannot exceed capacity Q.

The displayed objective is:
**sum of route travel distances + fixed vehicle cost × number of non-empty routes.**

The fixed vehicle cost is optional and defaults to zero. The app uses a fixed fleet upper bound; it may leave vehicles unused.

## Algorithm outline
1. Construct a feasible starting assignment with first-fit decreasing (largest demands first).
2. Randomly select one of three moves: relocate one customer, swap customers between two routes if both resulting loads remain feasible, or reverse a segment in one route.
3. Let Δ = candidate objective − current objective. Accept if Δ ≤ 0; otherwise accept with probability exp(−Δ/T).
4. Multiply temperature T by the cooling factor after each iteration.
5. Track and return the best feasible solution seen, rather than merely the final current state.

This is a heuristic. It does not certify global optimality. Results depend on instance, seed, initial temperature, cooling schedule, and iteration budget.

## Assumptions and limitations
- One depot; Euclidean/straight-line distances, not road-network travel distances.
- Identical vehicles with a common capacity.
- Positive integer demands; each customer is visited once and cannot be split.
- No time windows, pickup-and-delivery precedence, driver hours, traffic, service times, heterogeneous fleets, or stochastic travel.
- The theoretical minimum vehicle count shown is a lower bound `ceil(total demand / capacity)`; it need not be attainable due to indivisible customer demands.
- Total fleet capacity is checked before optimization. The greedy initializer can still fail on some packings even when aggregate capacity is sufficient; increase fleet size/capacity or adjust demands if that occurs.

## Educational use
Use the app to investigate how temperature, cooling rate, neighbourhood moves, and iteration count affect solution quality and search behaviour. Compare runs using different seeds and parameter settings. For operational deployment, replace Euclidean distances with a validated road-distance/time matrix and add the relevant business constraints.
