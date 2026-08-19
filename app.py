from src.economics import (
    calculate_annual_fuel_cost,
    calculate_total_annual_cost,
    calculate_cost_per_hour,
)
from src.ml_engine import (
    train_wangechy_model,
    predict_current_mission,
    feature_importance_table,
    prepare_ml_features,
    save_training_result,
    load_training_result,
    load_model_metadata,
    compute_brier_score,
    calibration_curve_points,
)
from src.decision_explanation import explain_aircraft
from src.confidence import calculate_data_confidence
from src.mission_dataset_v7 import generate_mission_dataset
from src.schema import enrich_engineering_results_for_ml
from matplotlib.ticker import MaxNLocator, FuncFormatter
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os

from src.data_pipeline import prepare_aircraft_data
from src.mission_profiles import MISSION_PROFILES
from src.mission_analysis import evaluate_aircraft_mission
from src.scoring import normalize_cost, calculate_weighted_score
from src.mc_engine import run_monte_carlo, FIDELITY
from src.explainability import compute_shap_values, summarize_shap_for_row, compute_fallback_contributions
from src.sensitivity import find_break_even_threshold


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="The Wangechy Wagon",
    page_icon="✈️",
    layout="wide"
)


# ==================================================
# LOAD DATA
# ==================================================

aircraft_df = prepare_aircraft_data()


# ==================================================
# TITLE
# ==================================================

st.title("✈️ The Wangechy Wagon")

st.subheader(
    "Aircraft Intelligence & Mission Decision Engine"
)

st.write(
    """
    A personal experimental decision-support system
    for exploring private aviation economics,
    mission suitability and aircraft selection.
    """
)


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.header("👑 Mission Configuration")


selected_profile = st.sidebar.selectbox(
    "Mission Profile",
    list(MISSION_PROFILES.keys()),
    key="mission_profile"
)


profile = MISSION_PROFILES[
    selected_profile
]


st.sidebar.caption(
    profile["description"]
)


annual_flight_hours = st.sidebar.number_input(
    "Annual flight hours",
    min_value=1.0,
    value=float(
        profile["annual_flight_hours"]
    ),
    step=50.0
)


mission_distance = st.sidebar.number_input(
    "Average trip distance (nm)",
    min_value=1.0,
    value=float(
        profile["average_trip_distance_nm"]
    ),
    step=250.0
)


mission_passengers = st.sidebar.number_input(
    "Average passengers",
    min_value=1,
    value=int(
        profile["average_passengers"]
    ),
    step=1
)


# ==================================================
# OPERATING ASSUMPTIONS
# ==================================================

st.sidebar.header("💰 Operating Assumptions")

fuel_price = st.sidebar.number_input(
    "Fuel price ($/gallon)",
    min_value=1.0,
    value=6.0,
    step=0.25
)


maintenance_cost_per_hour = st.sidebar.number_input(
    "Maintenance ($/hour)",
    min_value=0.0,
    value=700.0,
    step=50.0
)


hangar_cost = st.sidebar.number_input(
    "Annual hangar ($)",
    min_value=0.0,
    value=150_000.0,
    step=10_000.0
)


insurance_cost = st.sidebar.number_input(
    "Annual insurance ($)",
    min_value=0.0,
    value=100_000.0,
    step=10_000.0
)


crew_cost = st.sidebar.number_input(
    "Annual crew ($)",
    min_value=0.0,
    value=300_000.0,
    step=10_000.0
)

fixed_costs = hangar_cost + insurance_cost + crew_cost

# ==================================================
# AIRCRAFT EVALUATION ENGINE
# ==================================================

evaluation_results = []

# --------------------------------------------------
# CURRENT MISSION (sidebar inputs are authoritative)
# --------------------------------------------------

mission_hours = float(annual_flight_hours)
mission_distance = float(mission_distance)
mission_passengers = int(mission_passengers)

# ==================================================
# DECISION PRIORITIES
# ==================================================

st.sidebar.header("🎛️ Future Julie's Decision Priorities")

st.sidebar.caption(
    "How should the model decide what makes an aircraft desirable?"
)

range_priority = st.sidebar.slider(
    "Range",
    min_value=1,
    max_value=10,
    value=8,
    step=1,
    key="range_priority"
)

capacity_priority = st.sidebar.slider(
    "Passenger Capacity",
    min_value=1,
    max_value=10,
    value=5,
    step=1,
    key="capacity_priority"
)

cost_priority = st.sidebar.slider(
    "Operating Cost",
    min_value=1,
    max_value=10,
    value=6,
    step=1,
    key="cost_priority"
)

utilization_priority = st.sidebar.slider(
    "Utilization",
    min_value=1,
    max_value=10,
    value=7,
    step=1,
    key="utilization_priority"
)

# ==================================================
# NORMALIZE PRIORITIES
# ==================================================

total_priority = (
    range_priority
    + capacity_priority
    + cost_priority
    + utilization_priority
)

range_weight = range_priority / total_priority
capacity_weight = capacity_priority / total_priority
cost_weight = cost_priority / total_priority
utilization_weight = utilization_priority / total_priority

st.sidebar.divider()

st.sidebar.caption("Normalized decision weights")

st.sidebar.write(
    f"Range: **{range_weight:.0%}**"
)

st.sidebar.write(
    f"Capacity: **{capacity_weight:.0%}**"
)

st.sidebar.write(
    f"Cost: **{cost_weight:.0%}**"
)

st.sidebar.write(
    f"Utilization: **{utilization_weight:.0%}**"
)
# ==================================================
# EVALUATE EVERY AIRCRAFT
# ==================================================

for _, aircraft in aircraft_df.iterrows():

    # ----------------------------------------------
    # BUILD MISSION FOR THIS EVALUATION
    # ----------------------------------------------

    mission = {
        "annual_flight_hours": mission_hours,
        "average_trip_distance_nm": mission_distance,
        "average_passengers": mission_passengers
    }

    # ----------------------------------------------
    # MISSION PERFORMANCE
    # ----------------------------------------------

    mission_result = evaluate_aircraft_mission(
        aircraft,
        mission
    )

    # ----------------------------------------------
    # FUEL COST
    # ----------------------------------------------

    annual_fuel_cost = calculate_annual_fuel_cost(
        aircraft["fuel_burn_gph"],
        mission_hours,
        fuel_price
    )

    # ----------------------------------------------
    # FIXED COSTS
    # ----------------------------------------------

    fixed_costs = (
        hangar_cost
        + insurance_cost
        + crew_cost
    )

    # ----------------------------------------------
    # TOTAL ANNUAL OPERATING COST
    # ----------------------------------------------

    annual_cost = calculate_total_annual_cost(
        fixed_costs=fixed_costs,

        fuel_burn_gph=
            aircraft["fuel_burn_gph"],

        maintenance_cost_per_hour=
            maintenance_cost_per_hour,

        annual_flight_hours=
            mission_hours,

        fuel_price_per_gallon=
            fuel_price
    )

    # ----------------------------------------------
    # COST PER FLIGHT HOUR
    # ----------------------------------------------

    cost_per_hour = calculate_cost_per_hour(
        annual_cost,
        mission_hours
    )

    # ----------------------------------------------
    # DATA CONFIDENCE
    # ----------------------------------------------

    confidence_score = calculate_data_confidence(
        fuel_burn_basis=
            aircraft["fuel_burn_basis"],

        source_price=
            aircraft["source_price"],

        source_technical=
            aircraft["source_technical"]
    )

    # ----------------------------------------------
    # STORE AIRCRAFT RESULTS
    # ----------------------------------------------

    evaluation_results.append({

        "Aircraft":
            aircraft["aircraft"],

        "Manufacturer":
            aircraft["manufacturer"],

        "Category":
            aircraft["category"],

        "Purchase Price":
            aircraft["purchase_price_usd"],

        "Range":
            aircraft["max_range_nm"],

        "Passengers":
            aircraft["max_passengers"],

        "Fuel Burn":
            aircraft["fuel_burn_gph"],

        "Annual Fuel Cost":
            annual_fuel_cost,

        "Annual Operating Cost":
            annual_cost,

        "Cost / Hour":
            cost_per_hour,

        "Range Score":
            mission_result["range_score"],

        "Capacity Score":
            mission_result["capacity_score"],

        "Utilization Score":
            mission_result["utilization_score"],

        "Range Margin":
            mission_result["range_margin_nm"],

        "Data Confidence":
            confidence_score
    })


# ==================================================
# CREATE RESULTS DATAFRAME
# ==================================================

results_df = pd.DataFrame(
    evaluation_results
)

# ==================================================
# COST NORMALIZATION
# ==================================================

min_cost = results_df[
    "Annual Operating Cost"
].min()

max_cost = results_df[
    "Annual Operating Cost"
].max()


results_df["Cost Score"] = results_df[
    "Annual Operating Cost"
].apply(
    lambda cost:
        normalize_cost(
            cost,
            min_cost,
            max_cost
        )
)


# ==================================================
# FINAL MISSION SCORE
# ==================================================

results_df["Mission Fit"] = results_df.apply(

    lambda row:

        calculate_weighted_score(

            range_score=
                row["Range Score"],

            capacity_score=
                row["Capacity Score"],

            cost_score=
                row["Cost Score"],

            utilization_score=
                row["Utilization Score"],

            range_weight=
                range_weight,

            capacity_weight=
                capacity_weight,

            cost_weight=
                cost_weight,

            utilization_weight=
                utilization_weight
        ),

    axis=1
)


# ==================================================
# MISSION FIT DISPLAY HELPERS
# ==================================================
# Mission Fit remains internally normalized to 0–1 so the engineering
# scoring engine, ranking logic, Pareto analysis and ML pipeline keep
# their original semantics. All user-facing Mission Fit values are
# converted to the requested 0–100 scale through this helper.
def mission_fit_to_100(value):
    if pd.isna(value):
        return np.nan
    value = float(value)
    return value * 100.0 if abs(value) <= 1.0 else value


def mission_fit_display(value):
    return f"{mission_fit_to_100(value):.1f}/100"


# ==================================================
# RANK AIRCRAFT
# ==================================================

results_df = results_df.sort_values(
    "Mission Fit",
    ascending=False
).reset_index(
    drop=True
)


results_df["Rank"] = (
    results_df.index + 1
)

# ==================================================
# PARETO ANALYSIS
# ==================================================

def identify_pareto_aircraft(df):

    pareto_flags = []

    for i, row_i in df.iterrows():

        dominated = False

        for j, row_j in df.iterrows():

            if i == j:
                continue

            # Aircraft j is better if it has:
            # - higher mission fit
            # - lower annual operating cost

            better_or_equal_fit = (
                row_j["Mission Fit"]
                >= row_i["Mission Fit"]
            )

            better_or_equal_cost = (
                row_j["Annual Operating Cost"]
                <= row_i["Annual Operating Cost"]
            )

            strictly_better = (
                row_j["Mission Fit"]
                > row_i["Mission Fit"]
                or
                row_j["Annual Operating Cost"]
                < row_i["Annual Operating Cost"]
            )

            if (
                better_or_equal_fit
                and
                better_or_equal_cost
                and
                strictly_better
            ):
                dominated = True
                break

        pareto_flags.append(
            not dominated
        )

    return pareto_flags


results_df["Pareto Efficient"] = (
    identify_pareto_aircraft(results_df)
)

# ==================================================
# COST VS MISSION FIT
# ==================================================

st.header("📊 Cost vs Mission Fit")

st.caption(
    "Which aircraft gives the strongest mission capability "
    "without unnecessarily increasing operating cost?"
)

fig_pareto, ax_pareto = plt.subplots(figsize=(10, 6))

# Plot the SAME 0–100 Mission Fit coordinate used by the labels.
# This prevents the previous 0–1 vs 0–100 coordinate mismatch.
plot_df = results_df.copy()
plot_df["Mission Fit Display"] = plot_df["Mission Fit"].map(mission_fit_to_100)

# Deterministic offsets keep labels readable even when aircraft are close together.
label_offsets = [(7, 8), (7, -14), (7, 20), (-7, 8), (-7, -14), (-7, 20)]

for idx, (_, aircraft) in enumerate(plot_df.iterrows()):
    x = float(aircraft["Annual Operating Cost"])
    y = float(aircraft["Mission Fit Display"])
    is_pareto = bool(aircraft["Pareto Efficient"])

    ax_pareto.scatter(
        x,
        y,
        s=190 if is_pareto else 90,
        zorder=3,
        edgecolors="black",
        linewidths=0.8,
    )

    dx, dy = label_offsets[idx % len(label_offsets)]
    ax_pareto.annotate(
        str(aircraft["Aircraft"]),
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold" if is_pareto else "normal",
        ha="left" if dx > 0 else "right",
        va="bottom" if dy >= 0 else "top",
        bbox=dict(boxstyle="round,pad=0.2", alpha=0.75,
                  facecolor="white", edgecolor="none"),
        zorder=4,
    )

ax_pareto.set_xlabel("Annual Operating Cost ($)")
ax_pareto.set_ylabel("Mission Fit (0–100)")
ax_pareto.set_title("Aircraft Cost–Capability Frontier")
ax_pareto.set_ylim(0, 100)
ax_pareto.yaxis.set_major_locator(MaxNLocator(nbins=6))
ax_pareto.xaxis.set_major_locator(MaxNLocator(nbins=6))
ax_pareto.xaxis.set_major_formatter(
    FuncFormatter(lambda value, pos: f"${value/1_000_000:.1f}M"
                  if abs(value) >= 1_000_000
                  else f"${value/1_000:.0f}K")
)
ax_pareto.grid(True, alpha=0.25)
fig_pareto.tight_layout()

st.pyplot(fig_pareto, use_container_width=True)

# ==================================================
# FUEL EFFICIENCY
# ==================================================

st.header("⛽ Fuel Efficiency")

fuel_df = results_df[
    [
        "Aircraft",
        "Fuel Burn",
        "Annual Fuel Cost"
    ]
].copy()

fuel_df = fuel_df.sort_values(
    "Fuel Burn"
)

st.bar_chart(
    fuel_df.set_index("Aircraft")[
        "Fuel Burn"
    ]
)

lowest_fuel = fuel_df.iloc[0]

st.info(
    f"""
    **Lowest fuel burn:** {lowest_fuel["Aircraft"]}

    Estimated fuel consumption:
    **{lowest_fuel["Fuel Burn"]:,.0f} gallons/hour**

    Estimated annual fuel cost:
    **${lowest_fuel["Annual Fuel Cost"]:,.0f}**
    """
)

# ==================================================
# RANGE COMPARISON
# ==================================================

st.header("🌍 Range Comparison")

range_df = results_df[
    [
        "Aircraft",
        "Range",
        "Range Margin"
    ]
].copy()

range_df = range_df.sort_values(
    "Range",
    ascending=False
)

st.bar_chart(
    range_df.set_index("Aircraft")[
        "Range"
    ]
)

longest_range = range_df.iloc[0]

st.info(
    f"""
    **Longest range:** {longest_range["Aircraft"]}

    Maximum modeled range:
    **{longest_range["Range"]:,.0f} nm**

    Mission range margin:
    **{longest_range["Range Margin"]:,.0f} nm**
    """
)

# ==================================================
# MISSION FIT LEADERBOARD
# ==================================================

st.header("🏆 Mission Fit Leaderboard")

mission_fit_df = results_df[
    [
        "Aircraft",
        "Mission Fit",
        "Range Score",
        "Capacity Score",
        "Utilization Score",
        "Cost Score"
    ]
].copy()

mission_fit_df = mission_fit_df.sort_values(
    "Mission Fit",
    ascending=False
)

mission_fit_df["Mission Fit"] = (
    mission_fit_df["Mission Fit"].map(mission_fit_to_100).round(1)
)

st.dataframe(
    mission_fit_df,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# CANONICAL ENGINEERING DECISION
# ============================================================

if results_df is None or results_df.empty:
    raise ValueError(
        "The engineering model produced no aircraft results."
    )

# Keep the engineering ranking deterministic.
results_df = (
    results_df
    .sort_values(
        "Mission Fit",
        ascending=False
    )
    .reset_index(drop=True)
)

# ------------------------------------------------------------
# Canonical winner and runner-up
# ------------------------------------------------------------

best = results_df.iloc[0]

runner_up = (
    results_df.iloc[1]
    if len(results_df) > 1
    else None
)

# ------------------------------------------------------------
# Mission Fit display conversion
#
# Internal engineering scores are allowed to remain 0–1.
# The UI presents Mission Fit on a 0–100 scale.
# ------------------------------------------------------------

best_mission_fit = float(
    best["Mission Fit"]
)

if best_mission_fit <= 1.0:
    best_mission_fit_display = (
        best_mission_fit * 100
    )
else:
    best_mission_fit_display = (
        best_mission_fit
    )

# ------------------------------------------------------------
# Runner-up display score
# ------------------------------------------------------------

if runner_up is not None:

    runner_up_mission_fit = float(
        runner_up["Mission Fit"]
    )

    if runner_up_mission_fit <= 1.0:
        runner_up_mission_fit_display = (
            runner_up_mission_fit * 100
        )
    else:
        runner_up_mission_fit_display = (
            runner_up_mission_fit
        )

    # Decision margin is also expressed in points out of 100.
    decision_margin = (
        best_mission_fit_display
        -
        runner_up_mission_fit_display
    )

else:

    runner_up_mission_fit_display = None
    decision_margin = None


# ============================================================
# DECISION STRENGTH
# ============================================================

st.subheader("Decision Strength")

if decision_margin is None:

    st.info(
        f"""
        **Current recommendation**

        {best["Aircraft"]} is the only aircraft
        available in the evaluated fleet.
        """
    )

elif decision_margin >= 10:

    st.success(
        f"""
        🟢 **Strong recommendation**

        {best["Aircraft"]} leads the runner-up by
        **{decision_margin:.1f} Mission Fit points**.
        """
    )

elif decision_margin >= 3:

    st.warning(
        f"""
        🟡 **Competitive recommendation**

        {best["Aircraft"]} leads by only
        **{decision_margin:.1f} Mission Fit points**.

        Small changes in mission requirements or
        decision priorities could change the winner.
        """
    )

else:

    st.error(
        f"""
        🔴 **Highly sensitive decision**

        {best["Aircraft"]} leads by only
        **{decision_margin:.1f} Mission Fit points**.

        The recommendation should not be treated as definitive.
        """
    )
# DECISION SENSITIVITY
# ==================================================

st.header("🔮 What Could Change the Decision?")

st.write(
    """
    The model's recommendation depends on the relative
    importance assigned to cost, range, passenger capacity,
    and utilization.
    """
)

st.write(
    f"""
    Current winner:

    **{best["Aircraft"]}**

    Current Mission Fit:

    **{best_mission_fit_display:.1f}/100**
    """
)

if runner_up is not None:
    st.write(
        f"""
        Runner-up:

        **{runner_up["Aircraft"]}**

        Mission Fit:

        **{runner_up_mission_fit_display:.1f}/100**
        """
    )
else:
    st.write("Runner-up: **N/A** (single-aircraft fleet)")

st.caption(
    "Try changing the decision priorities in the sidebar "
    "and observe whether the ranking changes."
)

# Quick break-even sensitivity analysis
if st.sidebar.button("Compute break-even thresholds (distance, passengers & fuel)"):
    with st.spinner("Computing break-even thresholds (cost-aware)..."):
        base_mission = {
            "average_trip_distance_nm": mission_distance,
            "average_passengers": mission_passengers,
            "annual_flight_hours": mission_hours,
            "fuel_price": fuel_price,
        }
        try:
            # cost-aware deterministic thresholds
            dist_thresh, dist_new = find_break_even_threshold(
                aircraft_df,
                base_mission,
                "average_trip_distance_nm",
                mission_distance * 0.5,
                mission_distance * 2.0,
                tol=1.0,
                max_iter=20,
                cost_weight=cost_weight,
                fixed_costs=fixed_costs,
                maintenance_cost_per_hour=maintenance_cost_per_hour,
            )

            pax_thresh, pax_new = find_break_even_threshold(
                aircraft_df,
                base_mission,
                "average_passengers",
                max(1, mission_passengers - 5),
                mission_passengers + 10,
                tol=1.0,
                max_iter=20,
                cost_weight=cost_weight,
                fixed_costs=fixed_costs,
                maintenance_cost_per_hour=maintenance_cost_per_hour,
            )

            fuel_thresh, fuel_new = find_break_even_threshold(
                aircraft_df,
                base_mission,
                "fuel_price",
                max(0.1, fuel_price * 0.5),
                fuel_price * 2.0,
                tol=0.5,
                max_iter=20,
                cost_weight=cost_weight,
                fixed_costs=fixed_costs,
                maintenance_cost_per_hour=maintenance_cost_per_hour,
            )

            st.subheader("Break-even analysis (cost-aware)")
            if dist_thresh is None:
                st.write("No winner change found within the analyzed distance range.")
            else:
                st.write(f"Increasing mission distance to ~{dist_thresh:.0f} nm would change the winner to {dist_new}.")

            if pax_thresh is None:
                st.write("No winner change found within the analyzed passenger range.")
            else:
                st.write(f"Changing passenger count to ~{pax_thresh:.0f} passengers would change the winner to {pax_new}.")

            if fuel_thresh is None:
                st.write("No winner change found within the analyzed fuel price range.")
            else:
                st.write(f"Changing fuel price to ~${fuel_thresh:.2f}/gallon would change the winner to {fuel_new}.")

            # Monte Carlo validation around any found thresholds
            def _run_mc_for_param(param_name, value, delta_fraction=0.10):
                low = max(0.0, value * (1.0 - delta_fraction))
                mid = float(value)
                high = value * (1.0 + delta_fraction)

                samples = [("low", low), ("mid", mid), ("high", high)]

                for label, v in samples:
                    st.write(f"Running small MC for {param_name} {label}={v}")
                    m = base_mission.copy()
                    m[param_name] = v
                    try:
                        agg, meta = run_monte_carlo(
                            aircraft_df,
                            m,
                            mission_hours,
                            m.get("fuel_price", fuel_price),
                            maintenance_cost_per_hour,
                            fixed_costs,
                            fidelity="STANDARD",
                            fidelity_params=None,
                            seed=42,
                            cost_weight=mc_cost_weight,
                        )

                        top = agg.sort_values("win_frequency", ascending=False).head(5)
                        st.table(top[["Aircraft", "win_frequency", "success_probability", "median_cost"]])

                    except Exception as e:
                        st.warning(f"MC validation failed for {param_name}={v}: {e}")

            if pax_thresh is not None:
                st.markdown("**Monte Carlo validation around passenger threshold**")
                _run_mc_for_param("average_passengers", pax_thresh, delta_fraction=0.10)

            if fuel_thresh is not None:
                st.markdown("**Monte Carlo validation around fuel price threshold**")
                _run_mc_for_param("fuel_price", fuel_thresh, delta_fraction=0.10)

            if dist_thresh is not None:
                st.markdown("**Monte Carlo validation around distance threshold**")
                _run_mc_for_param("average_trip_distance_nm", dist_thresh, delta_fraction=0.10)

        except Exception as e:
            st.error(f"Break-even analysis failed: {e}")



# ==================================================
# MONTE CARLO SIMULATION
# ==================================================

st.sidebar.header("🔬 Monte Carlo Simulation")
mc_fidelity = st.sidebar.selectbox("Monte Carlo fidelity", list(FIDELITY.keys()), index=1)
mc_seed = st.sidebar.number_input("MC seed", value=42, step=1)
mc_quick_run = st.sidebar.checkbox("Quick (single-run) for FAST debugging", value=False)
# allow the user to adjust how strongly cost affects both deterministic break-evens and MC mission fit
st.sidebar.caption("How strongly should cost influence the decision during break-even/MC analysis?")
break_cost_influence = st.sidebar.slider("Cost influence (0% = ignore cost, 100% = cost-dominated)", min_value=0, max_value=100, value=int(cost_weight*100), step=5)
# normalized 0..1
mc_cost_weight = float(break_cost_influence) / 100.0
mc_button = st.sidebar.button("Run Monte Carlo")

# Quick sensitivity sweep button (distance / passengers / fuel)
mc_sensitivity = st.sidebar.button("Run quick sensitivity sweep")

if mc_button:
    with st.spinner("Running Monte Carlo draws — this may take a moment..."):
        base_mission = {
            "average_trip_distance_nm": mission_distance,
            "average_passengers": mission_passengers,
            "fuel_price": fuel_price,
        }

        fidelity_key = "FAST" if mc_quick_run else mc_fidelity
        try:
            agg, mc_meta, mc_draws = run_monte_carlo(
                aircraft_df,
                base_mission,
                mission_hours,
                fuel_price,
                maintenance_cost_per_hour,
                fixed_costs,
                fidelity=fidelity_key,
                fidelity_params=None,
                seed=int(mc_seed),
                return_draws=True,
                cost_weight=mc_cost_weight,
            )

            st.subheader("Monte Carlo Summary")
            st.write(f"Simulation fidelity: {mc_meta['fidelity']} — draws: {mc_meta['n_draws']} — seed: {mc_meta['seed']}")

            # show top winners by frequency
            top_winners = agg.sort_values("win_frequency", ascending=False).head(6).copy()
            top_winners["win_frequency_pct"] = (top_winners["win_frequency"] * 100).round(1)
            st.table(top_winners[["Aircraft", "win_frequency_pct", "success_probability", "median_cost"]])

            # Winner frequency bar chart
            chart_df = top_winners.set_index("Aircraft")["win_frequency"].sort_values(ascending=True)
            st.bar_chart(chart_df)

            # Save results in session state for later use (explainability / break-even)
            st.session_state["mc_agg"] = agg
            st.session_state["mc_meta"] = mc_meta
            st.session_state["mc_draws"] = mc_draws
            st.success("Monte Carlo completed")
        except Exception as e:
            st.error(f"Monte Carlo failed: {e}")

if mc_sensitivity:
    with st.spinner("Running quick sensitivity sweep (MC) — three points per parameter..."):
        sweep_results = {}
        delta = 0.10
        params = [
            ("average_trip_distance_nm", mission_distance),
            ("average_passengers", mission_passengers),
            ("fuel_price", fuel_price),
        ]

        for param, mid in params:
            st.subheader(f"Sensitivity: {param}")
            low = max(0.0, mid * (1.0 - delta))
            high = mid * (1.0 + delta)
            samples = [("low", low), ("mid", mid), ("high", high)]

            param_table_rows = []
            for label, val in samples:
                m = {"average_trip_distance_nm": mission_distance, "average_passengers": mission_passengers, "fuel_price": fuel_price}
                m[param] = val
                try:
                    agg, meta = run_monte_carlo(
                        aircraft_df,
                        m,
                        mission_hours,
                        m.get("fuel_price", fuel_price),
                        maintenance_cost_per_hour,
                        fixed_costs,
                        fidelity="STANDARD",
                        fidelity_params=None,
                        seed=int(mc_seed),
                        cost_weight=mc_cost_weight,
                    )

                    top = agg.sort_values("win_frequency", ascending=False).head(6).copy()
                    top["win_frequency_pct"] = (top["win_frequency"] * 100).round(1)
                    top_display = top[["Aircraft", "win_frequency_pct", "success_probability", "median_cost"]]
                    st.write(f"{label}: {val}")
                    st.table(top_display)

                    # collect for small chart
                    param_table_rows.append((label, val, top.iloc[0]["Aircraft"], float(top.iloc[0]["win_frequency"])))

                except Exception as e:
                    st.warning(f"MC failed for {param}={val}: {e}")

            # show a small summary bar of the top winner frequency across low/mid/high
            if param_table_rows:
                df_chart = pd.DataFrame(param_table_rows, columns=["point", "value", "top_aircraft", "win_freq"]).set_index("point")
                st.bar_chart(df_chart["win_freq"])



# ==================================================
# AIRCRAFT COMPARISON LAB
# ==================================================

st.header("🔬 Aircraft Comparison Lab")

aircraft_options = results_df[
    "Aircraft"
].tolist()

selected_comparison = st.multiselect(
    "Choose aircraft to compare",
    aircraft_options,
    default=aircraft_options[:2],
    max_selections=4,
    key="aircraft_comparison_lab"
)

if len(selected_comparison) >= 2:

    comparison_df = results_df[
        results_df["Aircraft"].isin(
            selected_comparison
        )
    ].copy()

    st.subheader("Operating Cost")

    st.bar_chart(
        comparison_df.set_index(
            "Aircraft"
        )[
            "Annual Operating Cost"
        ]
    )

    st.subheader("Fuel Burn")

    st.bar_chart(
        comparison_df.set_index(
            "Aircraft"
        )[
            "Fuel Burn"
        ]
    )

    st.subheader("Range")

    st.bar_chart(
        comparison_df.set_index(
            "Aircraft"
        )[
            "Range"
        ]
    )

    st.subheader("Mission Fit")

    comparison_fit_chart = comparison_df[
        ["Aircraft", "Mission Fit"]
    ].copy()
    comparison_fit_chart["Mission Fit"] = (
        comparison_fit_chart["Mission Fit"].map(mission_fit_to_100)
    )

    st.bar_chart(
        comparison_fit_chart.set_index("Aircraft")
    )

else:

    st.info(
        "Select at least two aircraft to compare."
    )

 # ==================================================
# JULIE VERDICT
# ==================================================

st.header("👑 Julie's Verdict")

winner_name = best["Aircraft"]
winner_cost = best["Annual Operating Cost"]
winner_fit = mission_fit_to_100(best["Mission Fit"])

if decision_margin is None:
    verdict = (
        f"Only one aircraft is available in the evaluated fleet; "
        f"the recommendation is deterministic and not a contested decision."
    )
    decision_margin_display = "N/A"

else:

    if decision_margin >= 10:
        verdict = (
            f"Okay. The model isn't being subtle. "
            f"{winner_name} is running away with this one."
        )

    elif decision_margin >= 3:
        verdict = (
            f"{winner_name} currently has the crown, "
            f"but the competition is close. "
            f"A change in priorities could dethrone it."
        )

    else:
        verdict = (
            f"This is messy. {winner_name} technically wins, "
            f"but the margin is tiny. Future Julie should "
            f"probably investigate the trade-offs before signing anything."
        )

    decision_margin_display = f"{decision_margin:.1f}"

st.markdown(
    f"""
    ### 👑 Current Wangechy Wagon

    **{winner_name}**

    {verdict}

    **Mission Fit:** {winner_fit:.1f}/100

    **Annual Operating Cost:** ${winner_cost:,.0f}

    **Decision Margin:** {decision_margin_display} points
    """
)
# ==================================================
# EXECUTIVE DECISION SUMMARY
# ==================================================

st.header("📋 Executive Decision Summary")

st.markdown(
    f"""
    **Mission profile:** {selected_profile}

    **Recommended aircraft:** {best["Aircraft"]}

    **Mission Fit:** {best_mission_fit_display:.1f}/100

    **Annual operating cost:** ${best["Annual Operating Cost"]:,.0f}

    **Operating cost/hour:** ${best["Cost / Hour"]:,.0f}

    **Maximum range:** {best["Range"]:,.0f} nm

    **Passenger capacity:** {best["Passengers"]}

    **Fuel burn:** {best["Fuel Burn"]:,.0f} gal/hr

    **Data confidence:** {best["Data Confidence"]:.0f}%

    **Runner-up:** {runner_up["Aircraft"] if runner_up is not None else "N/A"}

    **Recommendation margin:** {decision_margin:.1f} points
    """
    if decision_margin is not None
    else f"""
    **Mission profile:** {selected_profile}

    **Recommended aircraft:** {best["Aircraft"]}

    **Mission Fit:** {best_mission_fit_display:.1f}/100

    **Annual operating cost:** ${best["Annual Operating Cost"]:,.0f}

    **Operating cost/hour:** ${best["Cost / Hour"]:,.0f}

    **Maximum range:** {best["Range"]:,.0f} nm

    **Passenger capacity:** {best["Passengers"]}

    **Fuel burn:** {best["Fuel Burn"]:,.0f} gal/hr

    **Data confidence:** {best["Data Confidence"]:.0f}%

    **Runner-up:** N/A

    **Recommendation margin:** N/A
    """
)
# ==================================================
# BEST AIRCRAFT
# ==================================================

best = results_df.iloc[0]
# ==================================================
# TOP RECOMMENDATION
# ==================================================

# ==================================================
# WANGECHY WAGON CANDIDATE
# ==================================================

st.header("✈️ The Wangechy Wagon")

st.markdown(
    f"""
    ## {best["Aircraft"]}

    **{best["Manufacturer"]} · {best["Category"]}**

    *Current Wangechy Wagon candidate*
    """
)

# ==================================================
# WINNER METRICS
# ==================================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Mission Fit",
    f"{mission_fit_to_100(best['Mission Fit']):.1f}/100"
)

col2.metric(
    "Annual Operating Cost",
    f"${best['Annual Operating Cost']:,.0f}"
)

col3.metric(
    "Cost / Flight Hour",
    f"${best['Cost / Hour']:,.0f}"
)

col4.metric(
    "Range",
    f"{best['Range']:,.0f} nm"
)

col5, col6 = st.columns(2)

col5.metric(
    "Passenger Capacity",
    f"{best['Passengers']}"
)

col6.metric(
    "Data Confidence",
    f"{best['Data Confidence']:.0f}%"
)

# ==================================================
# DECISION PROFILE
# ==================================================

st.header("🎛️ Why This Aircraft Won")

st.write(
    "The recommendation changes according to the priorities "
    "you selected in the sidebar."
)

priority_col1, priority_col2, priority_col3, priority_col4 = st.columns(4)

priority_col1.metric(
    "Range Weight",
    f"{range_weight:.0%}"
)

priority_col2.metric(
    "Capacity Weight",
    f"{capacity_weight:.0%}"
)

priority_col3.metric(
    "Cost Weight",
    f"{cost_weight:.0%}"
)

priority_col4.metric(
    "Utilization Weight",
    f"{utilization_weight:.0%}"
)



# ==================================================
# WHAT WOULD JULIE DO?
# ==================================================

st.success(
    f"""
👑 **What Would Julie Do?**

Based on your current mission profile and decision
priorities, the model selects **{best["Aircraft"]}**
as the current Wangechy Wagon candidate.

**Mission Fit:** {best_mission_fit_display:.1f}/100

**Range:** {best["Range"]:,.0f} nm

**Passenger capacity:** {best["Passengers"]}

**Annual operating cost:** ${best["Annual Operating Cost"]:,.0f}

**Range margin:** {best["Range Margin"]:,.0f} nm

This isn't necessarily *the* Wangechy Wagon.

It's the aircraft currently winning the simulation.
"""
)


# ==================================================
# AIRCRAFT COMPARISON
# ==================================================

st.header("🔎 Compare the Aircraft")

st.write(
    """
    The model has evaluated every aircraft in the dataset.
    Choose any aircraft below to inspect its economics,
    mission performance and decision score.
    """
)

comparison_aircraft = st.selectbox(
    "Choose an aircraft to investigate",
    results_df["Aircraft"].tolist(),
    key="comparison_aircraft"
)

comparison_row = results_df[
    results_df["Aircraft"] == comparison_aircraft
].iloc[0]


# ==================================================
# SELECTED AIRCRAFT PROFILE
# ==================================================

st.subheader(
    f"🔍 {comparison_row['Aircraft']}"
)

st.caption(
    f"{comparison_row['Manufacturer']} · "
    f"{comparison_row['Category']}"
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Mission Fit",
    f"{mission_fit_to_100(comparison_row['Mission Fit']):.1f}/100"
)

col2.metric(
    "Annual Operating Cost",
    f"${comparison_row['Annual Operating Cost']:,.0f}"
)

col3.metric(
    "Cost / Flight Hour",
    f"${comparison_row['Cost / Hour']:,.0f}"
)

col4, col5, col6 = st.columns(3)

col4.metric(
    "Purchase Price",
    f"${comparison_row['Purchase Price']:,.0f}"
)

col5.metric(
    "Range",
    f"{comparison_row['Range']:,.0f} nm"
)

col6.metric(
    "Passengers",
    f"{comparison_row['Passengers']}"
)


# ==================================================
# WHY DID THE MODEL SCORE IT THIS WAY?
# ==================================================

st.subheader("🧠 Decision Breakdown")

decision_data = pd.DataFrame({
    "Metric": [
        "Range Score",
        "Capacity Score",
        "Cost Score",
        "Utilization Score"
    ],

    "Score": [
        comparison_row["Range Score"],
        comparison_row["Capacity Score"],
        comparison_row["Cost Score"],
        comparison_row["Utilization Score"]
    ]
})

st.bar_chart(
    decision_data.set_index("Metric")
)


# ==================================================
# FULL AIRCRAFT COMPARISON
# ==================================================

# ==================================================
# AIRCRAFT COMPARISON ENGINE
# ==================================================

st.header("🔎 Aircraft Comparison Arena")

st.write(
    """
    The Wangechy Wagon isn't interested in simply finding
    the most expensive aircraft.

    This section compares every aircraft in the dataset
    across cost, fuel consumption, range, capacity and
    overall mission suitability.
    """
)

# ==================================================
# FULL AIRCRAFT RANKING
# ==================================================

st.header("🏆 Full Fleet Ranking")

ranking_display = results_df[
    [
        "Rank",
        "Aircraft",
        "Category",
        "Mission Fit",
        "Annual Operating Cost",
        "Cost / Hour",
        "Range",
        "Fuel Burn",
        "Data Confidence"
    ]
].copy()

ranking_display["Mission Fit"] = (
    ranking_display["Mission Fit"]
    .map(mission_fit_to_100)
    .round(1)
)

ranking_display["Annual Operating Cost"] = (
    ranking_display["Annual Operating Cost"]
    .map(lambda x: f"${x:,.0f}")
)

ranking_display["Cost / Hour"] = (
    ranking_display["Cost / Hour"]
    .map(lambda x: f"${x:,.0f}")
)

ranking_display["Range"] = (
    ranking_display["Range"]
    .map(lambda x: f"{x:,.0f} nm")
)

ranking_display["Fuel Burn"] = (
    ranking_display["Fuel Burn"]
    .map(lambda x: f"{x:,.0f} gal/hr")
)

ranking_display["Data Confidence"] = (
    ranking_display["Data Confidence"]
    .map(lambda x: f"{x:.0f}%")
)

st.dataframe(
    ranking_display,
    use_container_width=True,
    hide_index=True
)

# ==================================================
# WHAT IF ANALYSIS
# ==================================================

st.header("🔮 What If Julie Changed Her Mind?")

st.caption(
    "Change the priorities in the sidebar and watch the fleet reorder itself."
)

first_place = results_df.iloc[0]
second_place = results_df.iloc[1]

what_if_col1, what_if_col2 = st.columns(2)

with what_if_col1:

    st.subheader("👑 Current Winner")

    st.metric(
        "Aircraft",
        first_place["Aircraft"]
    )

    st.write(
        f"Mission Fit: "
        f"**{mission_fit_to_100(first_place['Mission Fit']):.1f}/100**"
    )

with what_if_col2:

    st.subheader("🥈 Runner-Up")

    st.metric(
        "Aircraft",
        second_place["Aircraft"]
    )

    st.write(
        f"Mission Fit: "
        f"**{mission_fit_to_100(second_place['Mission Fit']):.1f}/100**"
    )

winner_margin = (
    mission_fit_to_100(first_place["Mission Fit"])
    - mission_fit_to_100(second_place["Mission Fit"])
)

st.info(
    f"""
    **Recommendation margin:** {winner_margin:.1f} points

    The current winner scores
    **{winner_margin:.1f} points higher**
    than the runner-up under your current priorities.
    """
)

# ==================================================
# COST COMPARISON
# ==================================================

st.subheader("💰 Annual Operating Cost")

cost_df = results_df[
    ["Aircraft", "Annual Operating Cost"]
].copy()

cost_df = cost_df.sort_values(
    "Annual Operating Cost",
    ascending=True
)

st.bar_chart(
    cost_df.set_index("Aircraft")
)

cheapest_aircraft = cost_df.iloc[0]

st.caption(
    f"💸 Lowest annual operating cost: "
    f"**{cheapest_aircraft['Aircraft']}** "
    f"at ${cheapest_aircraft['Annual Operating Cost']:,.0f}."
)


# ==================================================
# FUEL BURN COMPARISON
# ==================================================

st.subheader("⛽ Fuel Burn")

fuel_df = results_df[
    ["Aircraft", "Fuel Burn"]
].copy()

fuel_df = fuel_df.sort_values(
    "Fuel Burn",
    ascending=True
)

st.bar_chart(
    fuel_df.set_index("Aircraft")
)

most_efficient_fuel = fuel_df.iloc[0]

st.caption(
    f"⛽ Lowest estimated fuel burn: "
    f"**{most_efficient_fuel['Aircraft']}** "
    f"at {most_efficient_fuel['Fuel Burn']:,.0f} GPH."
)


# ==================================================
# ANNUAL FUEL COST
# ==================================================

st.subheader("⛽ Annual Fuel Cost")

annual_fuel_df = results_df[
    ["Aircraft", "Annual Fuel Cost"]
].copy()

annual_fuel_df = annual_fuel_df.sort_values(
    "Annual Fuel Cost",
    ascending=True
)

st.bar_chart(
    annual_fuel_df.set_index("Aircraft")
)

lowest_fuel_cost = annual_fuel_df.iloc[0]

st.caption(
    f"💵 Lowest estimated annual fuel cost: "
    f"**{lowest_fuel_cost['Aircraft']}** "
    f"at ${lowest_fuel_cost['Annual Fuel Cost']:,.0f}."
)


# ==================================================
# PURCHASE PRICE
# ==================================================

st.subheader("💎 Purchase Price")

purchase_df = results_df[
    ["Aircraft", "Purchase Price"]
].copy()

purchase_df = purchase_df.sort_values(
    "Purchase Price",
    ascending=True
)

st.bar_chart(
    purchase_df.set_index("Aircraft")
)


# ==================================================
# RANGE
# ==================================================

st.subheader("🌍 Maximum Range")

range_df = results_df[
    ["Aircraft", "Range"]
].copy()

range_df = range_df.sort_values(
    "Range",
    ascending=True
)

st.bar_chart(
    range_df.set_index("Aircraft")
)

longest_range = range_df.iloc[-1]

st.caption(
    f"🌍 Longest range: "
    f"**{longest_range['Aircraft']}** "
    f"at {longest_range['Range']:,.0f} nm."
)


# ==================================================
# PASSENGER CAPACITY
# ==================================================

st.subheader("👥 Passenger Capacity")

capacity_df = results_df[
    ["Aircraft", "Passengers"]
].copy()

capacity_df = capacity_df.sort_values(
    "Passengers",
    ascending=True
)

st.bar_chart(
    capacity_df.set_index("Aircraft")
)


# ==================================================
# MISSION FIT
# ==================================================

st.subheader("🏆 Overall Mission Fit")

mission_df = results_df[
    ["Aircraft", "Mission Fit"]
].copy()

mission_df = mission_df.sort_values(
    "Mission Fit",
    ascending=True
)

mission_df["Mission Fit"] = (
    mission_df["Mission Fit"].map(mission_fit_to_100)
)

st.bar_chart(
    mission_df.set_index("Aircraft")
)


# ==================================================
# COST VS RANGE
# ==================================================

st.subheader("⚖️ Cost vs Range")

st.write(
    """
    This comparison helps reveal the trade-off between
    operating economics and long-distance capability.
    """
)

cost_range_df = results_df[
    [
        "Aircraft",
        "Annual Operating Cost",
        "Range"
    ]
].copy()

st.dataframe(
    cost_range_df,
    use_container_width=True,
    hide_index=True
)


# ==================================================
# COST VS MISSION FIT
# ==================================================

st.subheader("🧠 Cost vs Mission Fit")

cost_fit_df = results_df[
    [
        "Aircraft",
        "Annual Operating Cost",
        "Mission Fit"
    ]
].copy()

cost_fit_df["Mission Fit"] = (
    cost_fit_df["Mission Fit"].map(mission_fit_to_100).round(1)
)

st.dataframe(
    cost_fit_df,
    use_container_width=True,
    hide_index=True
)


# ==================================================
# WINNER VS CHEAPEST
# ==================================================

st.subheader("👑 Winner vs Cheapest")

cheapest = results_df.loc[
    results_df["Annual Operating Cost"].idxmin()
]

best_fit = results_df.iloc[0]

col1, col2 = st.columns(2)

with col1:

    st.markdown("### 🏆 Best Overall")

    st.write(
        f"**{best_fit['Aircraft']}**"
    )

    st.metric(
        "Mission Fit",
        f"{mission_fit_to_100(best_fit['Mission Fit']):.1f}/100"
    )

    st.metric(
        "Annual Cost",
        f"${best_fit['Annual Operating Cost']:,.0f}"
    )


with col2:

    st.markdown("### 💰 Cheapest to Operate")

    st.write(
        f"**{cheapest['Aircraft']}**"
    )

    st.metric(
        "Mission Fit",
        f"{mission_fit_to_100(cheapest['Mission Fit']):.1f}/100"
    )

    st.metric(
        "Annual Cost",
        f"${cheapest['Annual Operating Cost']:,.0f}"
    )


# ==================================================
# DECISION SUMMARY
# ==================================================

st.subheader("🧠 What the Model Is Seeing")

st.markdown(
    f"""
    **🏆 Best overall:** {best_fit['Aircraft']}

    **💰 Cheapest to operate:** {cheapest['Aircraft']}

    **⛽ Lowest fuel burn:** {most_efficient_fuel['Aircraft']}

    **🌍 Longest range:** {longest_range['Aircraft']}

    **👥 Highest capacity:**
    {results_df.loc[
        results_df["Passengers"].idxmax()
    ]["Aircraft"]}

    The interesting part is that these categories do not
    necessarily produce the same winner.

    That's exactly why the Wangechy Wagon uses a weighted
    decision model rather than simply choosing the cheapest
    aircraft.
    """
)

# ==================================================
# FINAL VERDICT
# ==================================================

st.header("👑 The Wangechy Wagon Verdict")

st.markdown(
    f"""
    ### Current winner: **{best["Aircraft"]}**

    The model evaluated **{len(results_df)} aircraft**
    against the current mission profile.

    **Mission Fit:** {best_mission_fit_display:.1f}/100

    **Annual Operating Cost:** ${best["Annual Operating Cost"]:,.0f}

    **Cost per Flight Hour:** ${best["Cost / Hour"]:,.0f}

    **Maximum Range:** {best["Range"]:,.0f} nm

    **Passenger Capacity:** {best["Passengers"]}

    **Data Confidence:** {best["Data Confidence"]:.0f}%

    The Wangechy Wagon is therefore not simply the most
    expensive aircraft in the dataset.

    It is the aircraft that currently produces the strongest
    combination of mission suitability, economics and
    operational characteristics according to the model.
    """
)
# ==================================================
# WHY THIS AIRCRAFT?
# ==================================================

st.header("🧠 Why did it win?")

winner_explanation = explain_aircraft(
    aircraft=best,
    mission_result={
        "range_score":
            best["Range Score"],

        "capacity_score":
            best["Capacity Score"],

        "range_margin_nm":
            best["Range Margin"]
    },
    cost_score=
        best["Cost Score"],
    mission_fit=
        best["Mission Fit"]
)


if winner_explanation["strengths"]:

    st.subheader("Strengths")

    for strength in winner_explanation["strengths"]:

        st.write(
            f"✅ {strength.capitalize()}"
        )


if winner_explanation["weaknesses"]:

    st.subheader("Trade-offs")

    for weakness in winner_explanation["weaknesses"]:

        st.write(
            f"⚠️ {weakness.capitalize()}"
        )
# ==================================================
# AIRCRAFT RANKINGS
# ==================================================

st.header("🏆 Aircraft Rankings")


ranking_display = results_df[
    [
        "Rank",
        "Aircraft",
        "Manufacturer",
        "Category",
        "Mission Fit",
        "Annual Operating Cost",
        "Cost / Hour"
    ]
].copy()


ranking_display["Mission Fit"] = (
    ranking_display["Mission Fit"]
    .map(mission_fit_to_100)
    .round(1)
)


st.dataframe(
    ranking_display,
    use_container_width=True,
    hide_index=True
)


# ==================================================
# MISSION SUITABILITY
# ==================================================

st.header("🎯 Mission Suitability")


selected_aircraft = st.selectbox(
    "Inspect aircraft",
    results_df["Aircraft"].tolist(),
    key="inspection_aircraft"
)


best = results_df[
    results_df["Aircraft"]
    == selected_aircraft
].iloc[0]


col1, col2, col3, col4 = st.columns(4)


col1.metric(
    "Mission Fit",
    f"{mission_fit_to_100(best['Mission Fit']):.1f}/100"
)


col2.metric(
    "Range",
    f"{best['Range']:,.0f} nm"
)


col3.metric(
    "Passenger Capacity",
    f"{best['Passengers']}"
)


col4.metric(
    "Range Margin",
    f"{best['Range Margin']:,.0f} nm"
)


# ==================================================
# COST ANALYSIS
# ==================================================

st.header("💰 Economics")


econ_col1, econ_col2, econ_col3 = st.columns(3)


econ_col1.metric(
    "Annual Fuel Cost",
    f"${best['Annual Fuel Cost']:,.0f}"
)


econ_col2.metric(
    "Annual Operating Cost",
    f"${best['Annual Operating Cost']:,.0f}"
)


econ_col3.metric(
    "Cost / Flight Hour",
    f"${best['Cost / Hour']:,.0f}"
)

# ==================================================
# SENSITIVITY ANALYSIS
# ==================================================

st.header("📈 What If? — Sensitivity Analysis")

st.write(
    """
    Explore how changes in your assumptions
    affect the aircraft's annual operating cost.
    """
)

sensitivity_type = st.selectbox(
    "Change assumption",
    [
        "Annual Flight Hours",
        "Fuel Price"
    ],
    key="sensitivity_type"
)
if sensitivity_type == "Annual Flight Hours":

    sensitivity_values = range(
        100,
        1001,
        100
    )

    sensitivity_results = []

    for hours in sensitivity_values:

        annual_cost = calculate_total_annual_cost(

            fixed_costs=
                hangar_cost
                + insurance_cost
                + crew_cost,

            fuel_burn_gph=
                best["Fuel Burn"],

            maintenance_cost_per_hour=
                maintenance_cost_per_hour,

            annual_flight_hours=
                hours,

            fuel_price_per_gallon=
                fuel_price
        )

        sensitivity_results.append({
            "Flight Hours": hours,
            "Annual Cost": annual_cost
        })


    sensitivity_df = pd.DataFrame(
        sensitivity_results
    ).set_index(
        "Flight Hours"
    )


    st.line_chart(
        sensitivity_df
    )
else:

    sensitivity_values = [
        round(x * 0.5, 2)
        for x in range(4, 21)
    ]

    sensitivity_results = []

    for price in sensitivity_values:

        annual_cost = calculate_total_annual_cost(

            fixed_costs=
                hangar_cost
                + insurance_cost
                + crew_cost,

            fuel_burn_gph=
                best["Fuel Burn"],

            maintenance_cost_per_hour=
                maintenance_cost_per_hour,

            annual_flight_hours=
                annual_flight_hours,

            fuel_price_per_gallon=
                price
        )

        sensitivity_results.append({
            "Fuel Price":
                price,

            "Annual Cost":
                annual_cost
        })


    sensitivity_df = pd.DataFrame(
        sensitivity_results
    ).set_index(
        "Fuel Price"
    )


    st.line_chart(
        sensitivity_df
    )

# ==================================================
# AIRCRAFT COMPARISON
# ==================================================

st.header("⚖️ Aircraft Comparison")


compare_aircraft = st.multiselect(
    "Select aircraft to compare",
    results_df["Aircraft"].tolist(),
    default=results_df[
        "Aircraft"
    ].head(2).tolist(),
    key="aircraft_comparison_multi"
)


if compare_aircraft:

    comparison_df = results_df[
        results_df["Aircraft"].isin(
            compare_aircraft
        )
    ][
        [
            "Aircraft",
            "Purchase Price",
            "Range",
            "Passengers",
            "Fuel Burn",
            "Annual Operating Cost",
            "Cost / Hour",
            "Mission Fit"
        ]
    ].copy()


    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# VISUAL: MISSION FIT
# ==================================================

st.header("📊 Mission Fit by Aircraft")


chart_df = results_df[
    [
        "Aircraft",
        "Mission Fit"
    ]
].copy()

chart_df["Mission Fit"] = (
    chart_df["Mission Fit"].map(mission_fit_to_100)
)

chart_df = chart_df.set_index("Aircraft")


st.bar_chart(
    chart_df
)


# ==================================================
# VISUAL: OPERATING COST
# ==================================================

st.header("💸 Annual Operating Cost")


cost_chart = results_df[
    [
        "Aircraft",
        "Annual Operating Cost"
    ]
].set_index(
    "Aircraft"
)


st.bar_chart(
    cost_chart
)


# ==================================================
# RAW DATA
# ==================================================

with st.expander(
    "🔬 Inspect model data"
):

    raw_display_df = results_df.copy()
    raw_display_df["Mission Fit"] = (
        raw_display_df["Mission Fit"].map(mission_fit_to_100).round(1)
    )

    st.dataframe(
        raw_display_df,
        use_container_width=True,
        hide_index=True
    )

# ============================================================
# V5 — MACHINE LEARNING DECISION ENGINE
# ============================================================

st.header("🤖 The Learning Engine")

st.write(
    "The learning engine trains a machine-learning model on the "
    "synthetic aircraft decisions generated by the engineering "
    "simulation, then applies the trained model to the current mission."
)


# ============================================================
# TRAIN THE ML MODEL
# ============================================================

@st.cache_resource(show_spinner=False)
def build_ml_model(training_data):

    return train_wangechy_model(
        training_data,
        random_state=42,
    )


# ============================================================
# V7 — CANONICAL SYNTHETIC MISSION DATASET FOR V8
# ============================================================
# V8 is contractually trained on the V7 mission dataset. Do NOT pass
# results_df directly and do NOT manufacture a separate V23 schema.
# The V7 generator is the single source for the ML training rows.

@st.cache_data(show_spinner="Generating V7 mission dataset…")
def build_v7_dataset(
    aircraft_records,
    n_missions,
    range_w,
    capacity_w,
    cost_w,
    utilization_w,
    fuel,
    maintenance,
    fixed,
    seed,
):
    aircraft_frame = pd.DataFrame(aircraft_records)
    dataset = generate_mission_dataset(
        aircraft_frame,
        n_missions=int(n_missions),
        range_weight=float(range_w),
        capacity_weight=float(capacity_w),
        cost_weight=float(cost_w),
        utilization_weight=float(utilization_w),
        fuel_price=float(fuel),
        maintenance_cost_per_hour=float(maintenance),
        fixed_costs=float(fixed),
        seed=int(seed),
    ).copy()

    # The installed generator may expose legacy names (Range/Passengers).
    # V8 requires the canonical V7 names below. Normalize the generated
    # V7 dataframe before it ever reaches the validator.
    # Build lookups from the actual aircraft master-data schema used by
    # prepare_aircraft_data() (name/max_range_nm/max_passengers).
    aircraft_name_col = next(
        (c for c in ["name", "Aircraft", "aircraft"] if c in aircraft_frame.columns),
        None,
    )
    range_col = next(
        (c for c in ["max_range_nm", "Aircraft Range", "Range", "range_nm"] if c in aircraft_frame.columns),
        None,
    )
    capacity_col = next(
        (c for c in ["max_passengers", "Max Passengers", "Passengers", "passenger_capacity"] if c in aircraft_frame.columns),
        None,
    )

    range_lookup = (
        aircraft_frame.set_index(aircraft_name_col)[range_col].to_dict()
        if aircraft_name_col and range_col else {}
    )
    capacity_lookup = (
        aircraft_frame.set_index(aircraft_name_col)[capacity_col].to_dict()
        if aircraft_name_col and capacity_col else {}
    )

    if "Aircraft Range" not in dataset.columns:
        if "Range" in dataset.columns:
            dataset["Aircraft Range"] = dataset["Range"]
        else:
            dataset["Aircraft Range"] = dataset["Aircraft"].map(range_lookup)

    if "Max Passengers" not in dataset.columns:
        # Never use the mission passenger requirement as the aircraft
        # capacity when the master-data capacity is available.
        dataset["Max Passengers"] = dataset["Aircraft"].map(capacity_lookup)
        if dataset["Max Passengers"].isna().any() and "Passengers" in dataset.columns:
            dataset["Max Passengers"] = dataset["Max Passengers"].fillna(dataset["Passengers"])

    # Keep the canonical V7 names while retaining all generated columns.
    required = [
        "Mission ID", "Aircraft", "Annual Flight Hours",
        "Trip Distance", "Passengers", "Aircraft Range",
        "Max Passengers", "Fuel Burn", "Annual Operating Cost",
        "Mission Fit", "Rank", "is_best",
    ]
    missing = [column for column in required if column not in dataset.columns]
    if missing:
        raise ValueError(
            "V7 dataset construction failed before V8 training. "
            f"Missing canonical columns: {missing}. "
            f"Generated columns: {list(dataset.columns)}"
        )

    return dataset


# Controls for V7 generation. These are intentionally separate from the
# current-mission results so changing the training size never changes the
# engineering recommendation itself.
v7_mission_count = 5_000  # Reduced default for interactive/run-time performance
v7_seed = 42

v7_dataset = build_v7_dataset(
    tuple(aircraft_df.to_dict("records")),
    v7_mission_count,
    range_weight,
    capacity_weight,
    cost_weight,
    utilization_weight,
    fuel_price,
    maintenance_cost_per_hour,
    fixed_costs,
    v7_seed,
)

# Legacy alias retained only for older UI references; V8 receives v7_dataset.
v23_dataset = v7_dataset

# The inference code references current_results_df. Keep this explicit alias
# tied to the canonical engineering results.
current_results_df = results_df.copy()

# ============================================================
# HARD V8 INPUT CONTRACT CHECK
# ============================================================

v8_required_columns = [
    "Mission ID", "Aircraft", "Annual Flight Hours", "Trip Distance",
    "Passengers", "Aircraft Range", "Max Passengers", "Fuel Burn",
    "Annual Operating Cost", "Mission Fit", "Rank", "is_best",
]
v8_missing = [c for c in v8_required_columns if c not in v7_dataset.columns]
if v8_missing:
    st.error(
        "V8 training was stopped before model training because the V7 "
        f"dataset is missing: {v8_missing}"
    )
    st.stop()

# ============================================================
# TRAINING
# ============================================================

# Machine-learning controls
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
model_file_default = MODEL_DIR / "wangechy_model.joblib"

ml_training = None

st.sidebar.header("🧠 ML Training Controls")
training_missions = st.sidebar.number_input(
    "V7 training missions",
    min_value=100,
    max_value=100_000,
    value=int(v7_mission_count),
    step=100,
    key="v7_training_missions",
)

n_estimators = st.sidebar.slider(
    "RandomForest n_estimators",
    min_value=50,
    max_value=500,
    value=300,
    step=10,
    key="rf_n_estimators",
)

max_depth = st.sidebar.slider(
    "RandomForest max_depth (0 = None)",
    min_value=0,
    max_value=50,
    value=12,
    step=1,
    key="rf_max_depth",
)

min_samples_leaf = st.sidebar.slider(
    "RandomForest min_samples_leaf",
    min_value=1,
    max_value=10,
    value=2,
    step=1,
    key="rf_min_samples_leaf",
)

load_persisted = st.sidebar.checkbox(
    "Load most recent persisted model if available",
    value=True,
    key="ml_load_persisted",
)

background_training = st.sidebar.checkbox(
    "Run training in background (non-blocking)",
    value=False,
    key="ml_background",
)

persist_after_train = st.sidebar.checkbox(
    "Save trained model to disk after training",
    value=True,
    key="ml_persist_after",
)

train_button = st.sidebar.button("Train ML model", key="train_ml")

# Training status file (simple file-based status for background activity)
training_status_file = MODEL_DIR / "training_status.json"


def _write_training_status(status: dict):
    import json
    try:
        training_status_file.write_text(json.dumps(status))
    except Exception:
        pass


def _read_training_status():
    import json
    try:
        if training_status_file.exists():
            return json.loads(training_status_file.read_text())
    except Exception:
        pass
    return None


# ============================================================
# Model Manager (persisted models)
# ============================================================
# Provides a simple in-app model browser to inspect, load, and delete
# persisted models created by the training pipeline. Uses the
# persistence helpers in src.ml_engine (save/load + metadata).

st.sidebar.header("📦 Model Manager")

# Show training status if background training used
status = _read_training_status()
if status:
    st.sidebar.markdown("**Training status**")
    st.sidebar.write(status)

# List persisted models
models_list = sorted(MODEL_DIR.glob("wangechy_*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True)
selected_model = None
if models_list:
    model_names = [p.name for p in models_list]
    chosen = st.sidebar.selectbox("Persisted models", ["(none)"] + model_names, index=0)
    if chosen != "(none)":
        selected_model = MODEL_DIR / chosen
        meta = None
        try:
            meta = load_model_metadata(selected_model)
        except Exception:
            meta = None
        st.sidebar.write({"model": chosen, "metadata": meta})

        if st.sidebar.button("Load selected model"):
            try:
                ml_training = load_training_result(str(selected_model))
                st.sidebar.success(f"Loaded model {chosen}")
            except Exception as e:
                st.sidebar.error(f"Failed to load model: {e}")

        if st.sidebar.button("Delete selected model"):
            try:
                # remove model file and its metadata
                meta_path = selected_model.with_suffix(selected_model.suffix + ".meta.json")
                selected_model.unlink()
                if meta_path.exists():
                    meta_path.unlink()
                st.sidebar.success(f"Deleted model {chosen}")
            except Exception as e:
                st.sidebar.error(f"Failed to delete model: {e}")
else:
    st.sidebar.write("No persisted models found.")


# Utility: create parameterized model filename
import hashlib, json, time

def _model_filename(params: dict, v7_params: dict) -> str:
    # Build a short hash from params and v7 params
    payload = json.dumps({"model": params, "v7": v7_params}, sort_keys=True).encode("utf-8")
    digest = hashlib.sha1(payload).hexdigest()[:10]
    ts = time.strftime("%Y%m%dT%H%M%S")
    name = f"wangechy_{ts}_{digest}.joblib"
    return name


# Optionally load the most recent model
if load_persisted:
    candidates = sorted(MODEL_DIR.glob("wangechy_*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True)
    if candidates:
        try:
            ml_training = load_training_result(str(candidates[0]))
            st.sidebar.success(f"Loaded persisted model: {candidates[0].name}")
        except Exception as e:
            st.sidebar.warning(f"Failed to load persisted model: {e}")


# Background training thread implementation
import threading

def _background_train(v7_nmissions, model_params, persist):
    # Write status
    _write_training_status({"status": "starting", "missions": v7_nmissions})
    try:
        v7_dataset_train = build_v7_dataset(
            tuple(aircraft_df.to_dict("records")),
            int(v7_nmissions),
            range_weight,
            capacity_weight,
            cost_weight,
            utilization_weight,
            fuel_price,
            maintenance_cost_per_hour,
            fixed_costs,
            v7_seed,
        )
        _write_training_status({"status": "training", "missions": v7_nmissions, "rows": len(v7_dataset_train)})
        training = train_wangechy_model(v7_dataset_train, random_state=v7_seed, model_params=model_params)
        # Save model file
        if persist:
            fname = _model_filename(model_params, {"n_missions": v7_nmissions})
            dest = MODEL_DIR / fname
            metadata = {"model_params": model_params, "v7_nmissions": int(v7_nmissions)}
            save_training_result(training, str(dest), metadata=metadata)
            _write_training_status({"status": "complete", "model": dest.name})
        else:
            _write_training_status({"status": "complete", "model": None})
    except Exception as e:
        _write_training_status({"status": "failed", "error": str(e)})


# If requested, start training (background or blocking)
if train_button:
    model_params = {
        "n_estimators": int(n_estimators),
        "max_depth": None if int(max_depth) == 0 else int(max_depth),
        "min_samples_leaf": int(min_samples_leaf),
    }

    if background_training:
        # Start thread and continue
        t = threading.Thread(target=_background_train, args=(training_missions, model_params, persist_after_train), daemon=True)
        t.start()
        st.sidebar.info("Background training started. Check the Model Manager or training status in the sidebar.")
    else:
        with st.spinner("Generating V7 dataset and training ML model..."):
            try:
                v7_dataset_train = build_v7_dataset(
                    tuple(aircraft_df.to_dict("records")),
                    int(training_missions),
                    range_weight,
                    capacity_weight,
                    cost_weight,
                    utilization_weight,
                    fuel_price,
                    maintenance_cost_per_hour,
                    fixed_costs,
                    v7_seed,
                )

                ml_training = train_wangechy_model(
                    v7_dataset_train,
                    random_state=v7_seed,
                    model_params=model_params,
                )

                st.success("ML training completed successfully.")

                if persist_after_train and ml_training is not None:
                    fname = _model_filename(model_params, {"n_missions": training_missions})
                    dest = MODEL_DIR / fname
                    metadata = {"model_params": model_params, "v7_nmissions": int(training_missions)}
                    save_training_result(ml_training, str(dest), metadata=metadata)
                    st.sidebar.success(f"Saved trained model to {dest.name}")

            except Exception as e:
                st.error(f"ML training failed: {e}")
                ml_training = None


# ============================================================
# EXTRACT TRAINING RESULTS (only if training/loading succeeded)
# ============================================================

if ml_training is not None:

    ml_model = ml_training.model

    ml_accuracy = float(ml_training.accuracy)
    ml_macro_f1 = float(ml_training.macro_f1)

    # Enrich engineering results with mission-level columns required for ML inference.
    # Build a capacity lookup from the master aircraft dataframe if available.
    capacity_lookup = None
    if "aircraft" in aircraft_df.columns and "max_passengers" in aircraft_df.columns:
        try:
            capacity_lookup = (
                aircraft_df.set_index("aircraft")["max_passengers"].to_dict()
            )
        except Exception:
            capacity_lookup = None

    ml_current_results = enrich_engineering_results_for_ml(
        current_results_df.copy(),
        mission_hours,
        mission_distance,
        mission_passengers,
        capacity_lookup=capacity_lookup,
    )

    # Validate that ML feature preparation will succeed before invoking the model.
    try:
        _ = prepare_ml_features(ml_current_results)
    except Exception as e:
        st.error(
            "ML feature preparation failed for the current mission. "
            f"Details: {e}"
        )
        st.stop()

    ml_ranking = predict_current_mission(ml_model, ml_current_results)

else:
    st.info("No ML model available. Train a model in the sidebar or load a persisted model to enable AI recommendations.")
    ml_ranking = pd.DataFrame()

# ============================================================
# VALIDATE ML OUTPUT (only if ml_ranking has rows)
# ============================================================

ml_winner_name = None
ml_winner_probability = None

if not ml_ranking.empty:

    required_prediction_columns = [
        "Aircraft",
        "ML Win Probability",
        "ML Rank",
    ]

    missing_prediction_columns = [
        column
        for column in required_prediction_columns
        if column not in ml_ranking.columns
    ]

    if missing_prediction_columns:
        raise ValueError(
            "The ML engine returned an incomplete prediction table. "
            f"Missing columns: {missing_prediction_columns}"
        )

    # ML winner
    ml_winner = ml_ranking.iloc[0]

    ml_winner_name = str(ml_winner["Aircraft"])
    ml_winner_probability = float(ml_winner["ML Win Probability"])

else:
    # No ML ranking available; downstream UI sections will be skipped or show info
    st.info("ML ranking not available for this run. Train or load a model to enable AI features.")

# ============================================================
# ENGINEERING WINNER
# ============================================================
# Use the existing deterministic engineering results.
# This is NOT another ML model.
#
# It represents the explicit engineering-economic scoring model
# that evaluates range, capacity, utilization and operating cost.

engineering_results = (
    results_df
    .copy()
)


if engineering_results.empty:

    raise ValueError(
        "The engineering decision table is empty. "
        "The ML-versus-engineering comparison cannot be performed."
    )


engineering_winner = (
    engineering_results
    .iloc[0]
)

# Backward-compatible alias used by existing UI sections.
# "best" refers to the current engineering winner.
best = engineering_winner

engineering_winner_name = str(
    engineering_winner[
        "Aircraft"
    ]
)


# Only show ML-related results if a model was trained or loaded
if ml_training is not None and not ml_ranking.empty:

    # ============================================================
    # MODEL PERFORMANCE
    # ============================================================

    ml_col1, ml_col2, ml_col3, ml_col4 = st.columns(4)

    with ml_col1:
        st.metric("Holdout accuracy", f"{ml_accuracy * 100:.1f}%")

    with ml_col2:
        st.metric("Macro F1", f"{ml_macro_f1 * 100:.1f}%")

    with ml_col3:
        st.metric("Training missions", f"{ml_training.train_missions:,}")

    with ml_col4:
        st.metric("Test missions", f"{ml_training.test_missions:,}")

    # ============================================================
    # AI RECOMMENDATION
    # ============================================================

    st.subheader("✈️ AI Aircraft Recommendation")
    st.write(
        "The AI recommendation is generated by the trained machine-learning "
        "model. It is separate from the deterministic engineering-economic "
        "recommendation."
    )

    ai_col1, ai_col2 = st.columns(2)

    with ai_col1:
        st.metric("AI recommended aircraft", ml_winner_name)

    with ai_col2:
        st.metric("Model winner probability", f"{ml_winner_probability * 100:.1f}%")

    # ============================================================
    # AI VS ENGINEERING
    # ============================================================

    st.subheader("🧠 AI vs Engineering Decision")

    comparison_ml = pd.DataFrame(
        {
            "Decision System": [
                "Deterministic engineering-economic model",
                "Machine-learning model",
            ],
            "Recommendation": [
                engineering_winner_name,
                ml_winner_name,
            ],
        }
    )

    st.dataframe(comparison_ml, use_container_width=True, hide_index=True)

    if engineering_winner_name == ml_winner_name:
        st.success(f"🤝 Both systems currently recommend **{ml_winner_name}**.")
        st.caption(
            "The engineering-economic model reaches this recommendation "
            "through explicit aircraft-performance and cost calculations. "
            "The ML model reaches it by learning patterns from the "
            "synthetic decisions generated by that engineering model. "
            "Agreement is a consistency check, not proof of real-world superiority."
        )
    else:
        st.warning(
            f"⚡ The two decision systems disagree. "
            f"The deterministic engineering-economic model recommends "
            f"**{engineering_winner_name}**, while the machine-learning "
            f"model recommends **{ml_winner_name}**."
        )
        st.caption(
            "This disagreement is diagnostically useful: it indicates that "
            "the learned model and the explicit engineering decision logic "
            "are producing different rankings for the current mission."
        )

    # ============================================================
    # ML PROBABILITY RANKING
    # ============================================================

    st.subheader("🎯 AI Probability Ranking")

    ml_display = ml_ranking.copy()
    ml_display["ML Win Probability"] = (ml_display["ML Win Probability"] * 100).round(1)
    ml_display = ml_display.rename(columns={"ML Win Probability": "Model Winner Probability (%)"})
    st.dataframe(ml_display, use_container_width=True, hide_index=True)

    # ============================================================
    # LOCAL EXPLAINABILITY (SHAP)
    # ============================================================

    try:
        st.subheader("🧾 Why the ML recommended this (local explanation)")
        X_live = prepare_ml_features(ml_current_results)
        shap_values, expected = compute_shap_values(ml_model, X_live)
        # align row for winner
        row_mask = ml_current_results["Aircraft"] == ml_winner_name
        if not row_mask.any():
            st.info("ML winner not found in current features; cannot compute local explanation.")
        else:
            row_index = int(ml_current_results[row_mask].index[0])

            if shap_values is not None:
                contributions = summarize_shap_for_row(shap_values, X_live, X_live.columns.tolist(), row_idx=row_index, top_k=8)
                if contributions:
                    contrib_df = []
                    for c in contributions:
                        contrib_df.append({"Feature": c["feature"], "Value": c["value"], "Contribution (SHAP)": round(c["shap"], 4)})
                    st.table(contrib_df)
                else:
                    st.info("SHAP returned no contributions for this model/type.")
            else:
                # SHAP not available — compute a heuristic fallback using feature importances
                contributions = compute_fallback_contributions(ml_model, X_live, row_idx=row_index, top_k=8)
                if contributions:
                    st.warning("SHAP is not available; showing a heuristic local explanation derived from model feature importances.")
                    contrib_df = []
                    for c in contributions:
                        contrib_df.append({"Feature": c["feature"], "Value": c["value"], "Approx Contribution": round(c["shap"], 4)})
                    st.table(contrib_df)
                    st.caption("Note: this is a heuristic fallback, not a SHAP value. Install the 'shap' package for exact tree-based explanations.")
                else:
                    st.info("Local explanation not available: model does not expose feature importances and SHAP is not installed.")
    except Exception as e:
        st.warning(f"Local explainability failed: {e}")

    # ============================================================
    # FEATURE IMPORTANCE
    # ============================================================

    st.subheader("🔍 What the Model Is Learning")

    importance_df = feature_importance_table(ml_training)

    if not importance_df.empty:
        importance_display = importance_df.copy()
        importance_display["Importance"] = importance_display["Importance"].round(2)
        st.bar_chart(importance_display.set_index("Feature")["Importance"])

else:
    st.info("ML model is not available — train or load a model to see AI recommendations and metrics.")


# ============================================================
# MODEL EVALUATION
# ============================================================

if ml_training is not None:
    with st.expander(
        "🧪 Model evaluation details",
        expanded=False,
    ):

        st.write(
            "The model is evaluated using a grouped train/test split. "
            "Aircraft observations belonging to the same simulated mission "
            "are kept within the same split so that aircraft from one mission "
            "cannot appear in both training and testing."
        )

        st.text(
            ml_training.classification_report_text
        )

        # Calibration and reliability
        try:
            if getattr(ml_training, "test_y", None) is not None and getattr(ml_training, "test_probabilities", None) is not None:
                brier = compute_brier_score(ml_training.test_y, ml_training.test_probabilities)
                st.metric("Brier score", f"{brier:.4f}")

                cal = calibration_curve_points(ml_training.test_y, ml_training.test_probabilities, n_bins=10)
                cal_df = {
                    "bin_center": cal["bin_centers"],
                    "predicted_prob": cal["prob_pred"],
                    "observed_prob": cal["prob_true"],
                    "counts": cal["counts"],
                }
                st.dataframe(pd.DataFrame(cal_df), use_container_width=True)
            else:
                st.info("Calibration data not available for this model (test set probabilities not stored).")
        except Exception as e:
            st.warning(f"Calibration computation failed: {e}")
else:
    with st.expander(
        "🧪 Model evaluation details",
        expanded=False,
    ):
        st.info("No ML model available. Train or load a model to see evaluation details.")


# ============================================================
# TRAINING DATA INSPECTION
# ============================================================

with st.expander(
    "📦 Inspect learning dataset",
    expanded=False,
):

    st.write(
        "The learning dataset contains aircraft-level observations "
        "generated from simulated missions. The target variable "
        "`is_best` identifies the aircraft selected by the deterministic "
        "engineering-economic model for each mission."
    )


    preview_columns = [
        "Mission ID",
        "Aircraft",
        "Annual Flight Hours",
        "Trip Distance",
        "Passengers",
        "Annual Operating Cost",
        "Mission Fit",
        "Rank",
        "is_best",
    ]


    available_preview_columns = [
        column
        for column in preview_columns
        if column in v23_dataset.columns
    ]


    training_preview = v23_dataset[
        available_preview_columns
    ].head(100).copy()

    if "Mission Fit" in training_preview.columns:
        training_preview["Mission Fit"] = (
            training_preview["Mission Fit"].map(mission_fit_to_100).round(1)
        )

    st.dataframe(
        training_preview,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# TECHNICAL NOTE
# ============================================================

st.caption(
    "The ML model learns synthetic aircraft-selection decisions "
    "generated by the deterministic engineering-economic simulator. "
    "Its validation metrics therefore measure how well it learns "
    "the simulated decision environment; they do not establish "
    "real-world aircraft purchasing performance."
)