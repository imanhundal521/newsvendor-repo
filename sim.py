# simulation logic for the newsvendor problem (christmas tree lot version)
# keeping this separate from the streamlit app so it can be tested on its own

import math
import numpy as np
from statistics import NormalDist


# preset scenarios so you don't have to type everything in
# prices are per unit, demand is per selling period (a day, a season, a show)
SCENARIOS = {
    # christmas tree numbers are based on real data (see sources in the How it works tab):
    # price  - ~$84 for a real tree in 2025 (finder.com projection from NCTA survey data)
    # cost   - USDA 2022 ag census: $553M of cut trees / 14.5M trees = ~$38 a tree at the farm,
    #          growers said wholesale prices held steady for 2025 (Real Christmas Tree Board survey),
    #          so ~$40 with a little shipping
    # salvage - leftover trees mostly get given away or mulched, so $0
    # demand - a lot in a decent spot sells somewhere around 500 to 1,000 trees a season
    "Christmas trees": {
        "title": "Christmas Tree Order Simulator",
        "subtitle": "How many trees should the lot order before the season starts? "
                    "Anything left after Christmas gets given away or mulched.",
        "item": "trees",
        "cost": 40.0, "price": 84.0, "salvage": 0.0, "Q": 750,
        "dist": "Triangular", "params": {"low": 500.0, "mode": 750.0, "high": 1000.0},
    },
    "Bakery": {
        "title": "Bakery Order Simulator",
        "subtitle": "How many croissants should the bakery make each morning? "
                    "Day-olds get sold at a big discount.",
        "item": "croissants",
        "cost": 1.0, "price": 3.5, "salvage": 0.25, "Q": 80,
        "dist": "Poisson", "params": {"mean": 80.0},
    },
    "Newsstand": {
        "title": "Newsstand Order Simulator",
        "subtitle": "How many papers should the stand stock each day? "
                    "Unsold papers go back for a few cents of credit.",
        "item": "papers",
        "cost": 1.0, "price": 2.5, "salvage": 0.1, "Q": 150,
        "dist": "Normal", "params": {"mean": 150.0, "sd": 40.0},
    },
    "Concert merch": {
        "title": "Concert Merch Order Simulator",
        "subtitle": "How many t-shirts should the band bring to the show? "
                    "Leftovers get dumped cheap on the website later.",
        "item": "shirts",
        "cost": 8.0, "price": 35.0, "salvage": 4.0, "Q": 250,
        "dist": "Triangular", "params": {"low": 50.0, "mode": 200.0, "high": 500.0},
    },
}


def check_inputs(price, cost, salvage, dist, params):
    # returns a list of problems with the inputs (empty list = all good)
    problems = []

    if price <= cost:
        problems.append("Selling price has to be more than unit cost, otherwise you lose money on every sale.")
    if salvage >= cost:
        problems.append("Salvage value has to be less than unit cost, otherwise you'd just order an infinite amount.")
    if salvage > price:
        problems.append("Salvage value shouldn't be more than the selling price.")

    if dist == "Normal":
        if params["mean"] <= 0:
            problems.append("Mean demand has to be more than 0.")
        if params["sd"] <= 0:
            problems.append("Standard deviation has to be more than 0 (otherwise there's no randomness).")
    elif dist == "Poisson":
        if params["mean"] <= 0:
            problems.append("Mean demand has to be more than 0.")
    elif dist == "Uniform":
        if params["high"] <= params["low"]:
            problems.append("High needs to be bigger than Low.")
    elif dist == "Triangular":
        if params["high"] <= params["low"]:
            problems.append("High needs to be bigger than Low.")
        elif not (params["low"] <= params["mode"] <= params["high"]):
            problems.append("For Triangular, the numbers need to go Low <= Mode <= High.")

    return problems


def sample_demand(dist, params, n, rng):
    # draw n random demand values from the chosen distribution
    if dist == "Normal":
        demand = rng.normal(params["mean"], params["sd"], n)
    elif dist == "Uniform":
        demand = rng.uniform(params["low"], params["high"], n)
    elif dist == "Poisson":
        demand = rng.poisson(params["mean"], n)
    elif dist == "Triangular":
        demand = rng.triangular(params["low"], params["mode"], params["high"], n)
    else:
        raise ValueError("unknown distribution: " + dist)

    # demand has to be a whole number and can't be negative
    demand = np.round(demand)
    demand = np.maximum(demand, 0)
    return demand.astype(int)


def profit(Q, demand, price, cost, salvage):
    # sell whatever we can, salvage the leftovers, pay for everything we ordered
    sold = np.minimum(Q, demand)
    leftover = np.maximum(Q - demand, 0)
    return price * sold + salvage * leftover - cost * Q


def risk_stats(Q, demand, profits):
    # a few numbers that describe what can happen at a single Q
    sold = np.minimum(Q, demand)
    leftover = np.maximum(Q - demand, 0)
    lost_sales = np.maximum(demand - Q, 0)

    # fill rate = share of total demand we actually covered
    if demand.sum() > 0:
        fill_rate = sold.sum() / demand.sum()
    else:
        fill_rate = 1.0

    return {
        "avg_sold": sold.mean(),
        "avg_leftover": leftover.mean(),
        "avg_lost_sales": lost_sales.mean(),
        "fill_rate": fill_rate,
        "stockout_prob": (demand > Q).mean(),
        "profit_p5": np.percentile(profits, 5),
        "profit_p95": np.percentile(profits, 95),
        "prob_loss": (profits < 0).mean(),
    }


def q_range(demand, max_points=500):
    # go from 0 up to a bit past the high end of demand (99.5th percentile)
    top = int(np.ceil(1.1 * np.percentile(demand, 99.5)))
    # if demand is really big, skip some Qs so this doesn't take forever
    step = max(1, top // max_points)
    return np.arange(0, top + 1, step)


def confidence_interval(values, z=1.96):
    # 95% CI for the mean: mean +/- 1.96 * (sample std / sqrt(n))
    mean = np.mean(values)
    half_width = z * np.std(values, ddof=1) / np.sqrt(len(values))
    return mean, mean - half_width, mean + half_width


def expected_profit_curve(q_values, demand, price, cost, salvage):
    # use the SAME demand sample for every Q (common random numbers)
    # so differences between Qs come from Q itself and not from sampling noise
    # returns the mean profit at each Q plus the low/high ends of the 95% CI
    means, lows, highs = [], [], []
    for q in q_values:
        mean, low, high = confidence_interval(profit(q, demand, price, cost, salvage))
        means.append(mean)
        lows.append(low)
        highs.append(high)
    return np.array(means), np.array(lows), np.array(highs)


def ci_by_replications(dist, params, Q, price, cost, salvage, rep_counts, seed):
    # draw one big sample and use the first n values for each n,
    # so the only thing changing between rows is how many replications we use
    rng = np.random.default_rng(seed)
    demand = sample_demand(dist, params, max(rep_counts), rng)
    profits = profit(Q, demand, price, cost, salvage)

    rows = []
    for n in rep_counts:
        mean, low, high = confidence_interval(profits[:n])
        rows.append({"replications": n, "mean": mean, "low": low, "high": high,
                     "half_width": high - mean})
    return rows


def play_round(guess_q, best_q, dist, params, price, cost, salvage, days, rng):
    # simulate some random days and track running profit for the user's guess vs the best Q
    # both use the same demand each day so it's a fair fight
    demand = sample_demand(dist, params, days, rng)
    user_daily = profit(guess_q, demand, price, cost, salvage)
    best_daily = profit(best_q, demand, price, cost, salvage)
    return demand, user_daily, best_daily


def critical_fractile(price, cost, salvage):
    cu = price - cost    # underage cost - profit lost on each missed sale
    co = cost - salvage  # overage cost - money lost on each unsold unit
    return cu / (cu + co)


def implied_q(dist, params, fractile):
    # the order quantity where P(demand <= Q) = critical fractile
    if dist == "Normal":
        return NormalDist(params["mean"], params["sd"]).inv_cdf(fractile)
    elif dist == "Uniform":
        return params["low"] + fractile * (params["high"] - params["low"])
    elif dist == "Poisson":
        return poisson_quantile(params["mean"], fractile)
    elif dist == "Triangular":
        return triangular_quantile(params["low"], params["mode"], params["high"], fractile)
    else:
        raise ValueError("unknown distribution: " + dist)


def poisson_quantile(mean, fractile):
    # poisson is already whole numbers, so just add up probabilities
    # until we reach the fractile. doing it in logs so big means don't underflow
    k = 0
    total = 0.0
    while True:
        total += math.exp(k * math.log(mean) - mean - math.lgamma(k + 1))
        if total >= fractile:
            return k
        k += 1


def triangular_quantile(low, mode, high, fractile):
    # inverse cdf of the triangular distribution
    # the left side of the triangle covers this much of the probability
    left_share = (mode - low) / (high - low)
    if fractile < left_share:
        return low + math.sqrt(fractile * (high - low) * (mode - low))
    else:
        return high - math.sqrt((1 - fractile) * (high - low) * (high - mode))
