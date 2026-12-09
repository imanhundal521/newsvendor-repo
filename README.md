# Newsvendor Order Simulator

Streamlit app for the newsvendor problem. You pick how much to order before you know demand, and it simulates a bunch of random demand to find the best order quantity.

Comes with a few preset scenarios (christmas trees, bakery, newsstand, concert merch). The christmas tree one uses real 2025 price data and USDA cost data, sources are in the How it works tab. Shows expected profit with confidence intervals, the best Q vs the critical fractile Q, some risk stats at your Q, and a little game where you try to beat the optimal Q over 30 days.

To run it:

pip install -r requirements.txt
streamlit run app.py

To run the tests:

pytest

What's in here:

- app.py: the streamlit app (sidebar inputs, charts, tabs, the game)
- sim.py: all the simulation math, no streamlit stuff
- tests/test_sim.py: pytest tests for sim.py
- requirements.txt: python packages you need
- .streamlit/config.toml: the green/cream color theme
- .gitignore: keeps cache and junk files out of git
