import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import sim

st.set_page_config(page_title="Order Simulator", page_icon="🎄", layout="wide")

# ---- scenario picker ----
# the widget keys include the scenario name, so switching scenarios
# resets everything to that scenario's defaults
scenario = st.sidebar.selectbox("Scenario", list(sim.SCENARIOS.keys()))
s = sim.SCENARIOS[scenario]
item = s["item"]

st.title(s["title"])
st.caption(s["subtitle"])

# starting values for the demand inputs - use the scenario's numbers if it has them,
# otherwise make something reasonable up from its Q
base = s["Q"]
defaults = {"mean": float(base), "sd": base * 0.25, "low": base * 0.5,
            "mode": float(base), "high": base * 1.5}
defaults.update(s["params"])

# ---- sidebar inputs ----
st.sidebar.header(f"Costs and prices (per {item[:-1]})")
cost = st.sidebar.number_input("Unit cost", min_value=0.0, value=s["cost"], step=0.1,
                               key=f"cost_{scenario}")
price = st.sidebar.number_input("Selling price", min_value=0.0, value=s["price"], step=0.1,
                                key=f"price_{scenario}")
salvage = st.sidebar.number_input(f"Salvage value (leftover {item})", min_value=0.0,
                                  value=s["salvage"], step=0.1, key=f"salvage_{scenario}")
Q = st.sidebar.number_input(f"{item.capitalize()} to order (Q)", min_value=0, value=s["Q"],
                            step=1, key=f"Q_{scenario}")

st.sidebar.header("Demand")
dist_options = ["Normal", "Uniform", "Poisson", "Triangular"]
dist = st.sidebar.selectbox("Distribution", dist_options, index=dist_options.index(s["dist"]),
                            key=f"dist_{scenario}")
if dist == "Normal":
    mean = st.sidebar.number_input("Mean", value=defaults["mean"], key=f"mean_{scenario}")
    sd = st.sidebar.number_input("Standard deviation", min_value=0.0, value=defaults["sd"],
                                 key=f"sd_{scenario}")
    params = {"mean": mean, "sd": sd}
elif dist == "Uniform":
    low = st.sidebar.number_input("Low", min_value=0.0, value=defaults["low"], key=f"low_{scenario}")
    high = st.sidebar.number_input("High", min_value=0.0, value=defaults["high"], key=f"high_{scenario}")
    params = {"low": low, "high": high}
elif dist == "Poisson":
    mean = st.sidebar.number_input("Mean", min_value=0.1, value=defaults["mean"], key=f"mean_{scenario}")
    params = {"mean": mean}
elif dist == "Triangular":
    low = st.sidebar.number_input("Low", min_value=0.0, value=defaults["low"], key=f"low_{scenario}")
    mode = st.sidebar.number_input("Most likely (mode)", min_value=0.0, value=defaults["mode"],
                                   key=f"mode_{scenario}")
    high = st.sidebar.number_input("High", min_value=0.0, value=defaults["high"], key=f"high_{scenario}")
    params = {"low": low, "mode": mode, "high": high}

st.sidebar.header("Simulation")
n_reps = st.sidebar.number_input("Number of replications", min_value=100, value=5000, step=500)
seed = st.sidebar.number_input("Random seed", min_value=0, value=42, step=1)

# ---- input checks ----
# show every problem at once so you can fix them all in one go
problems = sim.check_inputs(price, cost, salvage, dist, params)
if problems:
    for p in problems:
        st.error(p)
    st.info("Fix the inputs in the sidebar and the results will show up.")
    st.stop()

# ---- run the simulation ----
rng = np.random.default_rng(int(seed))
demand = sim.sample_demand(dist, params, int(n_reps), rng)
profits = sim.profit(Q, demand, price, cost, salvage)

expected_profit, ci_low, ci_high = sim.confidence_interval(profits)
stats = sim.risk_stats(Q, demand, profits)

cf = sim.critical_fractile(price, cost, salvage)
best_q = sim.implied_q(dist, params, cf)

# expected profit for a range of Qs, all with the same demand sample
q_values = sim.q_range(demand)
curve, curve_low, curve_high = sim.expected_profit_curve(q_values, demand, price, cost, salvage)
best_index = curve.argmax()
sim_best_q = q_values[best_index]
sim_best_profit = curve[best_index]

# ---- metric cards ----
col1, col2, col3, col4 = st.columns(4)
col1.metric("Expected profit at your Q", f"${expected_profit:,.2f}",
            help=f"95% CI: ${ci_low:,.2f} to ${ci_high:,.2f}")
col2.metric("Best Q (simulated)", f"{sim_best_q} {item}",
            delta=f"{sim_best_q - Q:+d} vs your Q", delta_color="off")
col3.metric("Critical fractile Q", f"{best_q:.1f} {item}")
col4.metric("Chance of running out", f"{stats['stockout_prob']:.1%}")

tab1, tab2, tab_game, tab3 = st.tabs(["Optimal order", "Risk at your Q", "Play a round", "How it works"])

# ---- tab 1: optimal order ----
with tab1:
    st.write(f"Best Q from the simulation is **{sim_best_q}** {item}, with expected profit "
             f"**${sim_best_profit:,.2f}** (95% CI: ${curve_low[best_index]:,.2f} to "
             f"${curve_high[best_index]:,.2f}). The critical fractile formula says "
             f"**{best_q:.1f}**. You picked **{Q}**.")

    q_fig = go.Figure()
    # shaded 95% CI band: draw the upper edge, then fill down to the lower edge
    q_fig.add_trace(go.Scatter(x=q_values, y=curve_high, mode="lines", line=dict(width=0),
                               showlegend=False, hoverinfo="skip"))
    q_fig.add_trace(go.Scatter(x=q_values, y=curve_low, mode="lines", line=dict(width=0),
                               fill="tonexty", fillcolor="rgba(99, 110, 250, 0.2)",
                               name="95% CI"))
    q_fig.add_trace(go.Scatter(x=q_values, y=curve, mode="lines", name="Expected profit",
                               line=dict(color="rgb(99, 110, 250)")))
    q_fig.add_trace(go.Scatter(x=[sim_best_q], y=[sim_best_profit], mode="markers",
                               marker=dict(size=12, color="green"), name="Best Q (simulated)"))
    q_fig.add_vline(x=best_q, line_color="red", line_dash="dash",
                    annotation_text="Critical fractile Q")
    q_fig.add_vline(x=Q, line_color="gray", line_dash="dot", annotation_text="Your Q",
                    annotation_position="bottom right")
    q_fig.update_layout(xaxis_title=f"{item.capitalize()} ordered (Q)", yaxis_title="Expected profit")
    st.plotly_chart(q_fig, use_container_width=True)

# ---- tab 2: risk at your Q ----
with tab2:
    st.write(f"Expected profit at Q = {Q}: **${expected_profit:,.2f}** "
             f"(95% CI: ${ci_low:,.2f} to ${ci_high:,.2f})")
    st.caption("The 95% CI is the range the true expected profit most likely falls in. "
               "If you ran the simulation over and over, about 95% of intervals built this way would contain it.")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric(f"Avg leftover {item}", f"{stats['avg_leftover']:.1f}")
    s2.metric("Fill rate", f"{stats['fill_rate']:.1%}", help="% of total demand we were able to sell to")
    s3.metric("5th percentile profit", f"${stats['profit_p5']:,.2f}", help="basically a bad year")
    s4.metric("95th percentile profit", f"${stats['profit_p95']:,.2f}", help="basically a great year")

    s5, s6, s7, _ = st.columns(4)
    s5.metric(f"Avg {item} sold", f"{stats['avg_sold']:.1f}")
    s6.metric("Avg missed sales", f"{stats['avg_lost_sales']:.1f}")
    s7.metric("Chance of losing money", f"{stats['prob_loss']:.1%}")

    left, right = st.columns(2)
    with left:
        st.subheader("Profit histogram")
        fig = px.histogram(x=profits, nbins=50, labels={"x": "Profit"})
        fig.add_vline(x=stats["profit_p5"], line_color="orange", line_dash="dash",
                      annotation_text="5th pct")
        fig.add_vline(x=stats["profit_p95"], line_color="orange", line_dash="dash",
                      annotation_text="95th pct")
        fig.update_layout(yaxis_title="Count", height=350)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Simulated demand")
        demand_fig = px.histogram(x=demand, nbins=40, labels={"x": f"{item.capitalize()} demanded"})
        demand_fig.add_vline(x=Q, line_color="red", line_dash="dash", annotation_text="Your Q")
        demand_fig.update_layout(yaxis_title="Count", height=350)
        st.plotly_chart(demand_fig, use_container_width=True)

# ---- game tab: play a round ----
with tab_game:
    days = 30
    st.write(f"Guess how many {item} to order, then play {days} random days against the optimal Q. "
             "Both of you get the exact same demand each day. "
             "(no peeking at the Best Q card up top)")

    guess = st.number_input("Your guess", min_value=0, value=int(Q), step=1, key=f"guess_{scenario}")

    if "round_num" not in st.session_state:
        st.session_state.round_num = 0

    if st.button(f"Play {days} days"):
        st.session_state.round_num += 1
        # new random days every round, but still repeatable from the seed
        game_rng = np.random.default_rng([int(seed), st.session_state.round_num])
        game_demand, user_daily, best_daily = sim.play_round(
            guess, sim_best_q, dist, params, price, cost, salvage, days, game_rng)
        st.session_state.game = {"scenario": scenario, "guess": guess, "best": sim_best_q,
                                 "demand": game_demand, "user": user_daily, "best_daily": best_daily}

    game = st.session_state.get("game")
    # only show the last round if it was played with the current scenario
    if game and game["scenario"] == scenario:
        user_total = game["user"].sum()
        best_total = game["best_daily"].sum()
        day_nums = np.arange(1, days + 1)

        if game["guess"] == game["best"]:
            st.success(f"You picked the optimal Q exactly! Both made ${user_total:,.2f}.")
        elif user_total > best_total:
            st.success(f"You win! You made ${user_total:,.2f} vs ${best_total:,.2f} for the optimal Q. "
                       "Lucky days though, the optimal Q still wins on average.")
        elif user_total == best_total:
            st.info(f"Tie, both made ${user_total:,.2f}.")
        else:
            st.error(f"You lose. You made ${user_total:,.2f} vs ${best_total:,.2f} for the optimal Q "
                     f"(${best_total - user_total:,.2f} short).")

        g1, g2, g3 = st.columns(3)
        g1.metric("Your total profit", f"${user_total:,.2f}")
        g2.metric("Optimal Q total profit", f"${best_total:,.2f}")
        g3.metric("Days you did better", f"{(game['user'] > game['best_daily']).sum()} of {days}")

        game_fig = go.Figure()
        game_fig.add_trace(go.Scatter(x=day_nums, y=np.cumsum(game["user"]), mode="lines+markers",
                                      name=f"You (Q = {game['guess']})"))
        game_fig.add_trace(go.Scatter(x=day_nums, y=np.cumsum(game["best_daily"]), mode="lines+markers",
                                      name=f"Optimal (Q = {game['best']})"))
        game_fig.update_layout(xaxis_title="Day", yaxis_title="Cumulative profit", height=400)
        st.plotly_chart(game_fig, use_container_width=True)

        with st.expander("Day by day"):
            st.dataframe(pd.DataFrame({"day": day_nums, "demand": game["demand"],
                                       "your profit": game["user"].round(2),
                                       "optimal profit": game["best_daily"].round(2)}),
                         hide_index=True)

# ---- tab 3: how it works ----
with tab3:
    st.write(f"You have to decide how many {item} to get before you know how many people will want "
             "one. Too few and you miss sales, too many and you're stuck selling leftovers cheap. "
             "This is the newsvendor problem.")

    st.subheader("Profit formula")
    st.latex(r"\text{profit} = p \cdot \min(Q, D) + s \cdot \max(Q - D, 0) - c \cdot Q")
    st.write(f"p = selling price, c = unit cost, s = salvage value, Q = {item} ordered, D = demand")

    st.subheader("Simulation")
    st.write(f"Draws {int(n_reps):,} random demand values from the distribution you picked (rounded to "
             "whole numbers, no negatives), calculates profit for each and averages them. For the best Q "
             "it does this for a bunch of Qs using the same demand values each time (common random "
             "numbers) so the comparison between Qs is fair.")

    st.subheader("Critical fractile")
    st.latex(r"\frac{C_u}{C_u + C_o}, \quad C_u = p - c, \quad C_o = c - s")
    st.write("Cu = profit lost on a missed sale, Co = money lost on each leftover. The best Q is "
             f"where P(demand <= Q) equals this. With your numbers it's {cf:.1%}, so Q is about {best_q:.1f}.")

    st.subheader("Confidence intervals")
    st.latex(r"\bar{x} \pm 1.96 \cdot \frac{s}{\sqrt{n}}")
    st.write("Average profit +/- 1.96 x (std dev / sqrt(n)). Gets narrower with more replications, "
             "4x the replications cuts it about in half.")

    # show how the interval shrinks as replications go up
    with st.expander("How the confidence interval narrows with more replications"):
        rep_counts = sorted(set([500, 1000, 2500, 5000, 10000, 25000, 50000, int(n_reps)]))
        rows = sim.ci_by_replications(dist, params, Q, price, cost, salvage, rep_counts, int(seed))
        ci_table = pd.DataFrame(rows)

        ci_fig = go.Figure()
        ci_fig.add_trace(go.Scatter(
            x=ci_table["replications"], y=ci_table["mean"], mode="markers",
            error_y=dict(type="data", array=ci_table["half_width"]),
            name="Expected profit ± 95% CI"))
        # highlight the number of replications the user picked
        current = ci_table[ci_table["replications"] == int(n_reps)]
        ci_fig.add_trace(go.Scatter(
            x=current["replications"], y=current["mean"], mode="markers",
            marker=dict(size=14, color="red"), name="Your replications"))
        ci_fig.update_layout(xaxis_type="log", xaxis_title="Number of replications (log scale)",
                             yaxis_title="Expected profit", height=350)
        st.plotly_chart(ci_fig, use_container_width=True)

        st.dataframe(ci_table[["replications", "mean", "low", "high", "half_width"]].round(2),
                     hide_index=True)

    st.subheader("Where the christmas tree numbers come from")
    st.markdown(
        "- Price (~$84): 2025 projection by finder.com from National Christmas Tree Association "
        "survey data ([finder.com](https://www.finder.com/banking/cost-of-a-christmas-tree))\n"
        "- Cost (~$40): USDA 2022 Census of Agriculture, $553M in cut tree sales over 14.5M trees "
        "is about $38 a tree ([USDA ERS](https://www.ers.usda.gov/data-products/charts-of-note/110530)). "
        "Most growers kept wholesale prices flat for 2025 "
        "([Real Christmas Tree Board survey](https://www.prnewswire.com/news-releases/fourth-annual-survey-of-real-christmas-tree-growers-provides-a-market-outlook-with-steady-wholesale-prices-302559823.html)), "
        "plus a bit for shipping\n"
        "- Salvage ($0): leftover trees usually get given away or mulched\n"
        "- Demand (500 to 1,000 trees, most likely 750): roughly what a lot in a decent spot sells in a "
        "season, going off lot operator guides and local news. This one is the roughest guess, there's "
        "no good public data on single lot sales")
