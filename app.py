"""
Traffic Signal Control using Q-Learning
Simple Python Backend with Flask
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import random

app = Flask(__name__)
CORS(app)  # Allow HTML frontend to talk to this backend

# ─────────────────────────────────────────────
# Q-LEARNING SETUP
# ─────────────────────────────────────────────

# States: (cars_waiting_NS, cars_waiting_EW)
# We simplify to LOW / HIGH traffic on each direction
# State = (NS_traffic, EW_traffic)  where 0=Low, 1=High  → 4 states total

# Actions:
# 0 = Give GREEN to North-South
# 1 = Give GREEN to East-West

NUM_STATES = 4   # (Low,Low), (Low,High), (High,Low), (High,High)
NUM_ACTIONS = 2  # NS green or EW green

# Q-Table: rows = states, cols = actions  (initialized to 0)
Q = [[0.0] * NUM_ACTIONS for _ in range(NUM_STATES)]

# Hyperparameters (simple & explainable)
ALPHA = 0.1    # Learning rate  – how fast we update
GAMMA = 0.9    # Discount factor – how much we value future rewards
EPSILON = 0.2  # Exploration rate – try random actions 20% of time

# Simulation state
episode = 0
total_reward = 0.0
history = []   # Store last N steps for the frontend to display


def get_state(ns_cars, ew_cars):
    """Map car counts → state index 0-3."""
    ns_high = 1 if ns_cars >= 5 else 0
    ew_high = 1 if ew_cars >= 5 else 0
    return ns_high * 2 + ew_high  # 0,1,2,3


def get_reward(action, ns_cars, ew_cars):
    """
    Reward = cars that get to move minus cars that wait.
    Simple rule: whichever direction gets green, those cars move.
    """
    if action == 0:   # NS gets green
        moving = ns_cars
        waiting = ew_cars
    else:             # EW gets green
        moving = ew_cars
        waiting = ns_cars
    return moving - waiting   # positive = good decision


def choose_action(state):
    """Epsilon-greedy: explore sometimes, exploit best known action otherwise."""
    if random.random() < EPSILON:
        return random.randint(0, NUM_ACTIONS - 1)  # explore
    else:
        # Exploit: pick action with highest Q value
        return Q[state].index(max(Q[state]))


def update_q(state, action, reward, next_state):
    """Core Q-Learning update formula."""
    best_next = max(Q[next_state])
    Q[state][action] += ALPHA * (reward + GAMMA * best_next - Q[state][action])


# ─────────────────────────────────────────────
# API ROUTES
# ─────────────────────────────────────────────

@app.route("/step", methods=["POST"])
def step():
    """Run one step of the simulation."""
    global episode, total_reward

    # Randomly generate traffic (simulate cars arriving)
    ns_cars = random.randint(0, 10)
    ew_cars = random.randint(0, 10)

    state = get_state(ns_cars, ew_cars)
    action = choose_action(state)
    reward = get_reward(action, ns_cars, ew_cars)

    # Simulate next state (new random traffic)
    ns_next = random.randint(0, 10)
    ew_next = random.randint(0, 10)
    next_state = get_state(ns_next, ew_next)

    update_q(state, action, reward, next_state)

    total_reward += reward
    episode += 1

    step_info = {
        "episode": episode,
        "ns_cars": ns_cars,
        "ew_cars": ew_cars,
        "state": state,
        "action": action,
        "action_label": "NS Green" if action == 0 else "EW Green",
        "reward": reward,
        "total_reward": round(total_reward, 2),
        "q_table": Q,
    }

    history.append(step_info)
    if len(history) > 20:
        history.pop(0)

    return jsonify(step_info)


@app.route("/reset", methods=["POST"])
def reset():
    """Reset Q-table and counters."""
    global Q, episode, total_reward, history
    Q = [[0.0] * NUM_ACTIONS for _ in range(NUM_STATES)]
    episode = 0
    total_reward = 0.0
    history = []
    return jsonify({"message": "Reset done"})


@app.route("/history", methods=["GET"])
def get_history():
    return jsonify(history)


@app.route("/qtable", methods=["GET"])
def get_qtable():
    return jsonify({"q_table": Q, "episodes": episode})


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    print(f"Traffic Q-Learning Server running on port {port}")
    app.run(host="0.0.0.0", port=port)
