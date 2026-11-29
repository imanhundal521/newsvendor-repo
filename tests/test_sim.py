import os
import sys

import numpy as np

# so we can import sim.py from the folder above
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import sim


# ---- profit ----

def test_profit_hand_computed():
    # Q = 10, price 5, cost 2, salvage 0.5
    # demand 5:  sell 5 (25) + 5 leftover (2.5) - cost 20 = 7.5
    # demand 10: sell 10 (50) + 0 leftover - cost 20 = 30
    # demand 15: sell 10 (50) + 0 leftover - cost 20 = 30 (5 missed sales)
    result = sim.profit(10, np.array([5, 10, 15]), price=5, cost=2, salvage=0.5)
    assert np.allclose(result, [7.5, 30, 30])


def test_profit_zero_demand():
    # nobody shows up, everything gets salvaged: 10 * 0.5 - 10 * 2 = -15
    result = sim.profit(10, np.array([0]), price=5, cost=2, salvage=0.5)
    assert np.allclose(result, [-15])


def test_profit_order_nothing():
    # Q = 0 means no cost and no sales
    result = sim.profit(0, np.array([0, 50, 100]), price=5, cost=2, salvage=0.5)
    assert np.allclose(result, [0, 0, 0])


# ---- demand sampling ----

def test_demand_never_negative():
    rng = np.random.default_rng(1)
    # normal with a big sd compared to the mean would go negative a lot without the clip
    cases = [
        ("Normal", {"mean": 5, "sd": 50}),
        ("Uniform", {"low": 0, "high": 10}),
        ("Poisson", {"mean": 2}),
        ("Triangular", {"low": 0, "mode": 0, "high": 10}),
    ]
    for dist, params in cases:
        demand = sim.sample_demand(dist, params, 10000, rng)
        assert demand.min() >= 0, dist


def test_demand_is_whole_numbers():
    rng = np.random.default_rng(1)
    demand = sim.sample_demand("Normal", {"mean": 100, "sd": 25}, 1000, rng)
    assert np.issubdtype(demand.dtype, np.integer)


# ---- critical fractile / best Q ----

def test_critical_fractile():
    # Cu = 5 - 2 = 3, Co = 2 - 0.5 = 1.5, so 3 / 4.5 = 2/3
    assert abs(sim.critical_fractile(5, 2, 0.5) - 2 / 3) < 1e-9


def test_best_q_close_to_critical_fractile_q():
    # Normal(100, 25), price 5, cost 2, salvage 0.5 -> critical fractile Q is about 110.8
    params = {"mean": 100, "sd": 25}
    rng = np.random.default_rng(42)
    demand = sim.sample_demand("Normal", params, 20000, rng)

    q_values = sim.q_range(demand)
    curve, _, _ = sim.expected_profit_curve(q_values, demand, 5, 2, 0.5)
    sim_best_q = q_values[curve.argmax()]

    cf_q = sim.implied_q("Normal", params, sim.critical_fractile(5, 2, 0.5))
    assert abs(sim_best_q - cf_q) <= 3


# ---- input checks ----

def test_good_inputs_have_no_problems():
    assert sim.check_inputs(5, 2, 0.5, "Normal", {"mean": 100, "sd": 25}) == []


def test_bad_inputs_get_caught():
    # salvage more than cost
    assert len(sim.check_inputs(5, 2, 3, "Normal", {"mean": 100, "sd": 25})) > 0
    # price less than cost
    assert len(sim.check_inputs(1, 2, 0.5, "Normal", {"mean": 100, "sd": 25})) > 0
    # uniform with high below low
    assert len(sim.check_inputs(5, 2, 0.5, "Uniform", {"low": 100, "high": 50})) > 0
    # triangular with the mode outside low/high
    assert len(sim.check_inputs(5, 2, 0.5, "Triangular", {"low": 50, "mode": 200, "high": 150})) > 0
    # negative mean
    assert len(sim.check_inputs(5, 2, 0.5, "Poisson", {"mean": -5})) > 0
