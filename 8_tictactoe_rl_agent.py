# ## Experiment 8: Tic-Tac-Toe Reinforcement Learning agent (Q-learning)
# Trains by self-play, evaluates against a random player, then lets you play against the bot.


import random, pickle
from collections import defaultdict

WIN_LINES = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]

def winner(b):
    for a, c, d in WIN_LINES:
        if b[a] != " " and b[a] == b[c] == b[d]:
            return b[a]
    return "draw" if " " not in b else None

def moves(b): return [i for i, v in enumerate(b) if v == " "]

def show_board(b):
    for r in range(3):
        print(" " + " | ".join(b[r*3:r*3+3]))
        if r < 2: print("---+---+---")

class QAgent:
    def __init__(self, alpha=0.3, gamma=0.95, eps=1.0):
        self.Q = defaultdict(float)       # key: (state_string, action)
        self.alpha, self.gamma, self.eps = alpha, gamma, eps

    def choose(self, b, greedy=False):
        acts = moves(b)
        if not greedy and random.random() < self.eps:
            return random.choice(acts)
        qs = [self.Q[("".join(b), a)] for a in acts]
        best = max(qs)
        return random.choice([a for a, q in zip(acts, qs) if q == best])

    def update(self, s, a, r, s2, done):
        key = ("".join(s), a)
        target = r if done else r + self.gamma * max(self.Q[("".join(s2), a2)] for a2 in moves(s2))
        self.Q[key] += self.alpha * (target - self.Q[key])

def play_training_game(agent, opponent_random=False):
    """Self-play: both X and O use the same Q-table, from the mover's own perspective
    (we flip symbols so the agent always sees itself as 'X')."""
    b = [" "] * 9
    player = "X"
    last = {"X": None, "O": None}           # (state, action) per player
    flip = {"X": "O", "O": "X", " ": " "}
    while True:
        view = b if player == "X" else [flip[c] for c in b]
        a = agent.choose(view) if not (opponent_random and player == "O") else random.choice(moves(b))
        if last[player] is not None and not (opponent_random and player == "O"):
            ps, pa = last[player]
            agent.update(ps, pa, 0, view, False)      # no reward mid-game
        if not (opponent_random and player == "O"):
            last[player] = (list(view), a)
        b[a] = player
        w = winner(b)
        if w:
            for p in ["X", "O"]:
                if opponent_random and p == "O": continue
                if last[p] is None: continue
                ps, pa = last[p]
                nv = b if p == "X" else [flip[c] for c in b]
                r = 0.5 if w == "draw" else (1 if w == p else -1)
                agent.update(ps, pa, r, nv, True)
            return w
        player = "O" if player == "X" else "X"

agent = QAgent()
EPISODES = 60000
for ep in range(1, EPISODES + 1):
    agent.eps = max(0.05, 1.0 - ep / (EPISODES * 0.8))     # decay exploration
    play_training_game(agent)
    if ep % 10000 == 0: print(f"episode {ep}/{EPISODES}, Q-table size = {len(agent.Q)}")

# ---- Evaluate vs random opponent (agent plays X then O) ----
def evaluate(agent, n=2000):
    flip = {"X": "O", "O": "X", " ": " "}
    stats = {"win": 0, "draw": 0, "loss": 0}
    for g in range(n):
        b = [" "] * 9
        agent_sym = "X" if g % 2 == 0 else "O"
        turn = "X"
        while True:
            if turn == agent_sym:
                view = b if agent_sym == "X" else [flip[c] for c in b]
                a = agent.choose(view, greedy=True)
            else:
                a = random.choice(moves(b))
            b[a] = turn
            w = winner(b)
            if w:
                stats["draw" if w == "draw" else ("win" if w == agent_sym else "loss")] += 1
                break
            turn = "O" if turn == "X" else "X"
    return {k: v / n for k, v in stats.items()}
print("Agent vs random:", evaluate(agent))

pickle.dump(dict(agent.Q), open("tictactoe_q.pkl", "wb"))

# ---- Play against the trained bot (you = O, bot = X moves first) ----
def human_game(agent, human="O"):
    bot = "X" if human == "O" else "O"
    flip = {"X": "O", "O": "X", " ": " "}
    b = [" "] * 9; turn = "X"
    print("Positions are 0-8 (left to right, top to bottom)")
    while True:
        show_board(b); print()
        if turn == human:
            while True:
                try:
                    a = int(input(f"Your move ({human}): "))
                    if a in moves(b): break
                except ValueError: pass
                print("Invalid move, try again.")
        else:
            view = b if bot == "X" else [flip[c] for c in b]
            a = agent.choose(view, greedy=True); print(f"Bot ({bot}) plays {a}")
        b[a] = turn
        w = winner(b)
        if w:
            show_board(b)
            print("Draw!" if w == "draw" else ("You win!" if w == human else "Bot wins!"))
            return
        turn = "O" if turn == "X" else "X"

human_game(agent)    # uncomment / run this cell to play
