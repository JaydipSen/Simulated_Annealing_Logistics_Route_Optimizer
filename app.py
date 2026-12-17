import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import time

st.set_page_config(page_title="Simulated Annealing Logistics Optimizer", page_icon="🚚", layout="wide")
st.title("🚚 Logistics Route Optimizer")
st.caption("A simulated annealing laboratory for the Capacitated Vehicle Routing Problem (CVRP)")
st.markdown("""
Optimize a fleet of delivery routes from one depot. Each customer has a location and a delivery demand;
each vehicle has a capacity. The objective is to reduce total travel distance while respecting capacity.
This is a simulation for teaching and experimentation, not a live dispatch system.
""")

def make_data(n, seed, spread):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, spread, size=(n, 2))
    demands = rng.integers(1, 10, size=n)
    return pd.DataFrame({"customer": [f"C{i+1}" for i in range(n)],
                         "x": xy[:,0], "y": xy[:,1], "demand": demands})

def distance_matrix(points):
    delta = points[:, None, :] - points[None, :, :]
    return np.sqrt((delta ** 2).sum(axis=2))

def route_distance(route, D, depot_idx):
    if not route:
        return 0.0
    return float(D[depot_idx, route[0]] + sum(D[a,b] for a,b in zip(route[:-1], route[1:])) + D[route[-1], depot_idx])

def solution_cost(routes, D, depot_idx, fixed_cost):
    return sum(route_distance(r, D, depot_idx) for r in routes) + fixed_cost * sum(bool(r) for r in routes)

def route_load(route, demands):
    return int(sum(demands[i] for i in route))

def initial_solution(demands, capacity, n_vehicles, rng):
    # First-fit decreasing gives a feasible starting solution when the instance is packable.
    order = sorted(range(len(demands)), key=lambda i: demands[i], reverse=True)
    routes = [[] for _ in range(n_vehicles)]
    loads = [0] * n_vehicles
    for customer in order:
        candidates = [v for v in range(n_vehicles) if loads[v] + demands[customer] <= capacity]
        if not candidates:
            return None
        # Put the item in the currently fullest feasible route to encourage consolidation.
        v = max(candidates, key=lambda k: loads[k])
        routes[v].append(customer)
        loads[v] += demands[customer]
    for r in routes:
        rng.shuffle(r)
    return routes

def neighbor(routes, demands, capacity, rng):
    new = [r.copy() for r in routes]
    nonempty = [i for i,r in enumerate(new) if r]
    if not nonempty:
        return new
    move = rng.choice(["relocate", "swap", "reverse"])
    if move == "relocate":
        src = int(rng.choice(nonempty))
        pos = int(rng.integers(len(new[src])))
        customer = new[src][pos]
        destinations = [v for v in range(len(new)) if v != src and
                        route_load(new[v], demands) + demands[customer] <= capacity]
        if destinations:
            dst = int(rng.choice(destinations))
            new[src].pop(pos)
            insert_at = int(rng.integers(len(new[dst]) + 1))
            new[dst].insert(insert_at, customer)
    elif move == "swap":
        pairs = [(a,b) for a in nonempty for b in nonempty if a < b and new[a] and new[b]]
        if pairs:
            a,b = pairs[int(rng.integers(len(pairs)))]
            ia = int(rng.integers(len(new[a]))); ib = int(rng.integers(len(new[b])))
            ca, cb = new[a][ia], new[b][ib]
            la = route_load(new[a], demands) - demands[ca] + demands[cb]
            lb = route_load(new[b], demands) - demands[cb] + demands[ca]
            if la <= capacity and lb <= capacity:
                new[a][ia], new[b][ib] = cb, ca
    else:
        v = int(rng.choice(nonempty))
        if len(new[v]) >= 2:
            i,j = sorted(rng.choice(len(new[v]), size=2, replace=False))
            new[v][i:j+1] = reversed(new[v][i:j+1])
    return new

def simulated_annealing(demands, D, capacity, n_vehicles, depot_idx, fixed_cost,
                        iterations, t0, cooling, seed):
    rng = np.random.default_rng(seed)
    current = initial_solution(demands, capacity, n_vehicles, rng)
    if current is None:
        return None, [], 0
    current_cost = solution_cost(current, D, depot_idx, fixed_cost)
    best = [r.copy() for r in current]
    best_cost = current_cost
    history = []
    accepted = 0
    temp = float(t0)
    for step in range(iterations):
        candidate = neighbor(current, demands, capacity, rng)
        candidate_cost = solution_cost(candidate, D, depot_idx, fixed_cost)
        delta = candidate_cost - current_cost
        if delta <= 0 or rng.random() < np.exp(-delta / max(temp, 1e-12)):
            current, current_cost = candidate, candidate_cost
            accepted += 1
        if current_cost < best_cost:
            best, best_cost = [r.copy() for r in current], current_cost
        history.append({"iteration": step + 1, "current_cost": current_cost,
                        "best_cost": best_cost, "temperature": temp})
        temp *= cooling
    return best, history, accepted

with st.sidebar:
    st.header("Problem settings")
    source = st.radio("Customer data", ["Generate sample", "Upload CSV"])
    n = st.slider("Number of customers", 5, 60, 25, disabled=(source != "Generate sample"))
    seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1)
    spread = st.slider("Map size", 20, 200, 100, disabled=(source != "Generate sample"))
    uploaded = st.file_uploader("CSV (customer, x, y, demand)", type=["csv"], disabled=(source != "Upload CSV"))
    st.divider()
    depot_x = st.number_input("Depot X", value=50.0)
    depot_y = st.number_input("Depot Y", value=50.0)
    capacity = st.number_input("Vehicle capacity", min_value=1, max_value=10000, value=25)
    vehicles = st.number_input("Number of vehicles", min_value=1, max_value=30, value=5)
    fixed_cost = st.number_input("Fixed cost per used vehicle", min_value=0.0, value=0.0, step=1.0)
    st.divider()
    st.subheader("Annealing controls")
    iterations = st.slider("Iterations", 500, 30000, 8000, step=500)
    initial_temp = st.number_input("Initial temperature", min_value=0.01, value=25.0, step=1.0)
    cooling = st.slider("Cooling factor", 0.900, 0.9999, 0.9950, step=0.0005, format="%.4f")
    run = st.button("Run optimization", type="primary", use_container_width=True)

if source == "Upload CSV":
    if uploaded is None:
        st.info("Upload a CSV with columns: customer, x, y, demand. A sample dataset is shown until a file is uploaded.")
        data = make_data(12, int(seed), 100)
    else:
        data = pd.read_csv(uploaded)
else:
    data = make_data(int(n), int(seed), int(spread))

required = {"x", "y", "demand"}
if not required.issubset(data.columns):
    st.error("CSV must contain x, y, and demand columns. An optional customer column supplies labels.")
    st.stop()
data = data.copy().reset_index(drop=True)
if "customer" not in data.columns:
    data["customer"] = [f"C{i+1}" for i in range(len(data))]
for col in ["x", "y", "demand"]:
    data[col] = pd.to_numeric(data[col], errors="coerce")
if data[["x","y","demand"]].isna().any().any() or (data["demand"] <= 0).any():
    st.error("Coordinates must be numeric and all demands must be positive numbers.")
    st.stop()
if not np.allclose(data["demand"], np.round(data["demand"])):
    st.error("For this educational implementation, demands must be whole numbers.")
    st.stop()
if len(data) == 0:
    st.error("At least one customer is required."); st.stop()

points = np.vstack(([float(depot_x), float(depot_y)], data[["x","y"]].to_numpy(dtype=float)))
demands = data["demand"].to_numpy(dtype=int)
D = distance_matrix(points)
total_demand = int(demands.sum())
minimum_vehicles = int(np.ceil(total_demand / int(capacity)))
c1,c2,c3,c4 = st.columns(4)
c1.metric("Customers", len(data))
c2.metric("Total demand", total_demand)
c3.metric("Capacity per vehicle", int(capacity))
c4.metric("Theoretical minimum vehicles", minimum_vehicles)
if total_demand > int(capacity) * int(vehicles):
    st.error(f"Infeasible capacity: total demand {total_demand} exceeds fleet capacity {int(capacity)*int(vehicles)}.")
    st.stop()

if "result_key" not in st.session_state:
    st.session_state.result_key = None
if run:
    with st.spinner("Searching for a low-distance feasible set of routes..."):
        result, hist, accepted = simulated_annealing(
            demands, D, int(capacity), int(vehicles), 0, float(fixed_cost),
            int(iterations), float(initial_temp), float(cooling), int(seed))
        st.session_state.result_key = {
            "routes": result, "history": hist, "accepted": accepted,
            "data_signature": (len(data), total_demand, int(capacity), int(vehicles), int(seed),
                               float(depot_x), float(depot_y), float(fixed_cost))
        }

result_obj = st.session_state.result_key
signature = (len(data), total_demand, int(capacity), int(vehicles), int(seed),
             float(depot_x), float(depot_y), float(fixed_cost))
if result_obj is not None and result_obj["data_signature"] == signature:
    routes = result_obj["routes"]
    history = result_obj["history"]
    if routes is None:
        st.error("Could not construct a feasible initial solution. Increase fleet capacity or number of vehicles.")
        st.stop()
    used = [(i,r) for i,r in enumerate(routes) if r]
    total_distance = sum(route_distance(r, D, 0) for r in routes)
    objective = solution_cost(routes, D, 0, float(fixed_cost))
    st.success("Optimization completed. The displayed result is the best feasible solution found, not a proof of global optimality.")
    a,b,c,d = st.columns(4)
    a.metric("Total travel distance", f"{total_distance:.2f}")
    b.metric("Vehicles used", len(used))
    c.metric("Best objective", f"{objective:.2f}")
    d.metric("Accepted moves", f"{result_obj['accepted']:,}")
    tab1,tab2,tab3,tab4 = st.tabs(["Route map", "Route details", "Convergence", "Data"])
    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data.x, y=data.y, mode="markers+text",
            text=data.customer.astype(str), textposition="top center", name="Customers",
            marker=dict(size=10, color=data.demand, colorscale="Viridis", showscale=True,
                        colorbar=dict(title="Demand"))))
        fig.add_trace(go.Scatter(x=[depot_x], y=[depot_y], mode="markers+text",
            text=["DEPOT"], textposition="bottom center", name="Depot",
            marker=dict(size=17, symbol="star", color="red")))
        palette = px.colors.qualitative.Plotly
        for k,(v,r) in enumerate(used):
            seq = [0] + [i+1 for i in r] + [0]
            fig.add_trace(go.Scatter(x=points[seq,0], y=points[seq,1], mode="lines+markers",
                name=f"Vehicle {v+1}", line=dict(width=2, color=palette[k % len(palette)]),
                marker=dict(size=5)))
        fig.update_layout(height=600, xaxis_title="X coordinate", yaxis_title="Y coordinate",
                          legend_title="Routes", title="Optimized delivery routes",
                          yaxis=dict(scaleanchor="x", scaleratio=1))
        st.plotly_chart(fig, use_container_width=True)
    with tab2:
        rows=[]
        for v,r in used:
            load=route_load(r,demands)
            names=[str(data.iloc[i].customer) for i in r]
            rows.append({"Vehicle":v+1,"Customer sequence":" → ".join(names),
                         "Load":load,"Capacity utilization":f"{100*load/int(capacity):.1f}%",
                         "Route distance":round(route_distance(r,D,0),2),
                         "Stops":len(r)})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.download_button("Download route plan CSV", pd.DataFrame(rows).to_csv(index=False),
                           "optimized_routes.csv", "text/csv")
    with tab3:
        h=pd.DataFrame(history)
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=h.iteration,y=h.current_cost,name="Current objective",opacity=.45))
        fig.add_trace(go.Scatter(x=h.iteration,y=h.best_cost,name="Best objective",line=dict(width=3)))
        fig.update_layout(height=430,xaxis_title="Iteration",yaxis_title="Objective value")
        st.plotly_chart(fig,use_container_width=True)
        st.line_chart(h.set_index("iteration")[["temperature"]], height=180)
    with tab4:
        st.dataframe(data, use_container_width=True, hide_index=True)
        st.download_button("Download customer data CSV", data.to_csv(index=False),
                           "customer_data.csv", "text/csv")
else:
    st.info("Configure the instance in the sidebar and select **Run optimization**. The initial screen shows the customer data.")
    preview=go.Figure()
    preview.add_trace(go.Scatter(x=data.x,y=data.y,mode="markers+text",text=data.customer,
                                 textposition="top center",name="Customers"))
    preview.add_trace(go.Scatter(x=[depot_x],y=[depot_y],mode="markers",name="Depot",
                                 marker=dict(symbol="star",size=16,color="red")))
    preview.update_layout(height=500,xaxis_title="X",yaxis_title="Y",
                          yaxis=dict(scaleanchor="x",scaleratio=1))
    st.plotly_chart(preview,use_container_width=True)
    st.dataframe(data,use_container_width=True,hide_index=True)

with st.expander("How simulated annealing works"):
    st.markdown("""
    1. **Initial solution:** customers are packed into capacity-feasible vehicle routes using first-fit decreasing.
    2. **Neighbour generation:** randomly relocate a customer, swap customers between routes, or reverse a segment within a route.
    3. **Acceptance:** improvements are accepted. A worse move with increase Δ is accepted with probability
       `exp(-Δ / T)`, allowing escape from local minima.
    4. **Cooling:** temperature is multiplied by the cooling factor after each iteration.
    5. **Best-so-far:** the best feasible solution encountered is retained and returned.

    The implementation uses Euclidean distance, one depot, deterministic random seeds, integer customer demands,
    identical vehicle capacities, and a fixed fleet size. It does not model time windows, traffic, road networks,
    split deliveries, or vehicle-specific constraints.
    """)
