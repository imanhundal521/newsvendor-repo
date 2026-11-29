# Newsvendor Order Simulator

Streamlit app for the newsvendor problem. You pick how much to order before you know demand, and it simulates a bunch of random demand to find the best order quantity.

Comes with a few preset scenarios (christmas trees, bakery, newsstand, concert merch). Shows expected profit with confidence intervals, the best Q vs the critical fractile Q, some risk stats at your Q, and a little game where you try to beat the optimal Q over 30 days.

To run it:

pip install -r requirements.txt
streamlit run app.py

app.py is the streamlit part and sim.py has the simulation code.
