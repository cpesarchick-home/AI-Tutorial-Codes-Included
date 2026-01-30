#!/usr/bin/env python3
"""
Meta-Cognitive Reasoning Controller Tutorial
=============================================

This tutorial teaches you how an AI agent can learn to CHOOSE between
different reasoning strategies based on task difficulty and resource constraints.

KEY CONCEPT: Instead of always using one reasoning method, the agent learns
when to use "fast but noisy" thinking vs "slow but accurate" thinking.
"""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

print("=" * 70)
print("META-COGNITIVE REASONING CONTROLLER TUTORIAL")
print("=" * 70)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {device}")

# ============================================================================
# PART 1: TASK DEFINITION
# ============================================================================
print("\n" + "=" * 70)
print("PART 1: DEFINING THE TASK ENVIRONMENT")
print("=" * 70)

print("""
We're teaching an AI to solve simple arithmetic problems (addition and
multiplication). The key insight is that different problems need different
levels of "thinking effort":

- Easy: 5 + 3 = 8 (can do quickly in your head)
- Medium: 12 * 7 = 84 (needs some thought)
- Hard: 47 * 18 = 846 (might need paper or calculator)

The AI will learn to allocate its "cognitive budget" wisely!
""")

OPS = ['+', '*']

def make_task():
    """Generate a random arithmetic task."""
    op = random.choice(OPS)
    if op == '+':
        a, b = random.randint(1, 99), random.randint(1, 99)
    else:
        a, b = random.randint(2, 19), random.randint(2, 19)
    return a, b, op

def true_answer(a, b, op):
    """Get the correct answer."""
    return a + b if op == '+' else a * b

def true_difficulty(a, b, op):
    """Classify problem difficulty: 0=easy, 1=medium, 2=hard."""
    if op == '+' and a <= 30 and b <= 30:
        return 0  # Easy addition
    if op == '*' and a <= 10 and b <= 10:
        return 1  # Medium multiplication
    return 2  # Hard

def heuristic_difficulty(a, b, op):
    """Estimate difficulty (0-1 scale) without knowing the true label."""
    score = 0
    if op == '*':
        score += 0.6  # Multiplication is harder
    score += max(a, b) / 100.0  # Bigger numbers = harder
    return min(score, 1.0)

# Demo task generation
print("Example tasks:")
for i in range(5):
    a, b, op = make_task()
    diff = true_difficulty(a, b, op)
    diff_names = {0: "EASY", 1: "MEDIUM", 2: "HARD"}
    print(f"  {a} {op} {b} = {true_answer(a, b, op)} [{diff_names[diff]}]")

# ============================================================================
# PART 2: THREE REASONING STRATEGIES
# ============================================================================
print("\n" + "=" * 70)
print("PART 2: THREE REASONING STRATEGIES (ACTIONS)")
print("=" * 70)

print("""
The agent can choose from 3 strategies, each with different trade-offs:

1. FAST HEURISTIC (cost: 0.5)
   - Quick estimation, sometimes wrong
   - Good for easy problems where precision isn't critical

2. DEEP CHAIN-OF-THOUGHT (cost: varies, ~0.4 per step)
   - Step-by-step calculation (like doing math by hand)
   - More accurate but uses more "budget"

3. TOOL SOLVER (cost: 1.2)
   - Uses a calculator tool - always correct
   - Highest cost but guaranteed accuracy
""")

def fast_heuristic(a, b, op):
    """Quick but noisy estimation."""
    if op == '+':
        base = a + b
        noise = random.choice([-2, -1, 0, 0, 0, 1, 2, 3])
    else:
        base = int(0.8 * a * b)  # Underestimate
        noise = random.choice([-5, -3, 0, 0, 2, 5, 8])
    return base + noise, 0.5

def deep_chain_of_thought(a, b, op, verbose=False):
    """Step-by-step calculation (like doing math by hand)."""
    if op == '+':
        x, y = a, b
        carry = 0
        pos = 1
        result = 0
        step = 0
        while x > 0 or y > 0 or carry:
            dx, dy = x % 10, y % 10
            s = dx + dy + carry
            carry, digit = divmod(s, 10)
            result += digit * pos
            x //= 10; y //= 10; pos *= 10
            step += 1
    else:
        result = 0
        step = 0
        for i, d in enumerate(reversed(str(b))):
            row = a * int(d) * (10 ** i)
            result += row
            step += 1
    return result, max(2.0, 0.4 * step)

def tool_solver(a, b, op):
    """Use a calculator tool - always correct."""
    return eval(f"{a}{op}{b}"), 1.2

ACTION_NAMES = ["fast", "deep", "tool"]

# Demo each strategy
print("\nDemo: 47 * 18 = 846")
print("-" * 40)

pred, cost = fast_heuristic(47, 18, '*')
print(f"  Fast heuristic: {pred} (cost: {cost}) - {'CORRECT' if pred == 846 else 'WRONG'}")

pred, cost = deep_chain_of_thought(47, 18, '*')
print(f"  Deep CoT:       {pred} (cost: {cost:.1f}) - {'CORRECT' if pred == 846 else 'WRONG'}")

pred, cost = tool_solver(47, 18, '*')
print(f"  Tool solver:    {pred} (cost: {cost}) - {'CORRECT' if pred == 846 else 'WRONG'}")

# ============================================================================
# PART 3: THE POLICY NETWORK
# ============================================================================
print("\n" + "=" * 70)
print("PART 3: THE POLICY NETWORK (THE 'BRAIN')")
print("=" * 70)

print("""
The PolicyNet is a small neural network that decides which strategy to use.

INPUT (10 features):
- Normalized operands (a/100, b/100)
- One-hot encoded operation (+, *)
- Estimated difficulty
- Remaining budget
- Recent error rate (exponential moving average)
- Last action taken (one-hot)

OUTPUT: Probability distribution over 3 actions [fast, deep, tool]
""")

MAX_BUDGET = 25.0

def encode_state(a, b, op, rem_budget, error_ema, last_action):
    """Convert task + context into a feature vector for the network."""
    a_n = a / 100.0
    b_n = b / 100.0
    op_plus = 1.0 if op == '+' else 0.0
    op_mul = 1.0 - op_plus
    diff_hat = heuristic_difficulty(a, b, op)
    rem_n = rem_budget / MAX_BUDGET
    last_onehot = [0.0, 0.0, 0.0]
    if last_action is not None:
        last_onehot[last_action] = 1.0
    feats = [
        a_n, b_n, op_plus, op_mul,
        diff_hat, rem_n, error_ema
    ] + last_onehot
    return torch.tensor(feats, dtype=torch.float32, device=device)

STATE_DIM = 10
N_ACTIONS = 3

class PolicyNet(nn.Module):
    """Neural network that learns to choose reasoning strategies."""
    def __init__(self, state_dim, hidden=48, n_actions=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions)
        )

    def forward(self, x):
        return self.net(x)  # Returns logits for each action

policy = PolicyNet(STATE_DIM, hidden=48, n_actions=N_ACTIONS).to(device)
optimizer = optim.Adam(policy.parameters(), lr=3e-3)

print(f"Policy network created with {sum(p.numel() for p in policy.parameters())} parameters")
print("\nNetwork architecture:")
print(policy)

# ============================================================================
# PART 4: REINFORCEMENT LEARNING TRAINING
# ============================================================================
print("\n" + "=" * 70)
print("PART 4: TRAINING WITH REINFORCEMENT LEARNING (REINFORCE)")
print("=" * 70)

print("""
The agent learns through trial and error:

REWARD = accuracy_reward - cost_penalty - budget_overage_penalty

- +1 for correct answer
- -0.25 * cost for computational effort
- Extra penalty if budget runs out

The REINFORCE algorithm adjusts the network to favor actions that led
to higher rewards. This is called "policy gradient" learning.
""")

GAMMA = 0.98  # Discount factor for future rewards
COST_PENALTY = 0.25
EPISODES = 600
STEPS_PER_EP = 20
ERROR_EMA_DECAY = 0.9

def run_episode(train=True):
    """Run one episode of tasks and update policy if training."""
    log_probs = []
    rewards = []
    info = []
    rem_budget = MAX_BUDGET
    error_ema = 0.0
    last_action = None

    for _ in range(STEPS_PER_EP):
        a, b, op = make_task()
        state = encode_state(a, b, op, rem_budget, error_ema, last_action)
        logits = policy(state)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample() if train else torch.argmax(logits)
        act_idx = int(action.item())

        # Execute chosen action
        if act_idx == 0:
            pred, cost = fast_heuristic(a, b, op)
        elif act_idx == 1:
            pred, cost = deep_chain_of_thought(a, b, op, verbose=False)
        else:
            pred, cost = tool_solver(a, b, op)

        # Calculate reward
        correct = (pred == true_answer(a, b, op))
        acc_reward = 1.0 if correct else 0.0
        budget_penalty = 0.0

        rem_budget -= cost
        if rem_budget < 0:
            budget_penalty = -1.5 * (abs(rem_budget) / MAX_BUDGET)

        step_reward = acc_reward - COST_PENALTY * cost + budget_penalty
        rewards.append(step_reward)

        if train:
            log_probs.append(dist.log_prob(action))

        err = 0.0 if correct else 1.0
        error_ema = ERROR_EMA_DECAY * error_ema + (1 - ERROR_EMA_DECAY) * err
        last_action = act_idx

        info.append({
            "correct": correct,
            "cost": cost,
            "difficulty": true_difficulty(a, b, op),
            "action": act_idx
        })

    # Policy gradient update (REINFORCE)
    if train:
        returns = []
        G = 0.0
        for r in reversed(rewards):
            G = r + GAMMA * G
            returns.append(G)
        returns = list(reversed(returns))
        returns_t = torch.tensor(returns, dtype=torch.float32, device=device)
        baseline = returns_t.mean()
        adv = returns_t - baseline  # Advantage: how much better than average
        loss = -(torch.stack(log_probs) * adv).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return rewards, info

print("\nTraining the meta-cognitive controller...")
print("-" * 40)

for ep in range(EPISODES):
    rewards, _ = run_episode(train=True)
    if (ep + 1) % 100 == 0:
        print(f"  Episode {ep+1:4d} | Avg reward: {np.mean(rewards):.3f}")

print("\nTraining complete!")

# ============================================================================
# PART 5: EVALUATION
# ============================================================================
print("\n" + "=" * 70)
print("PART 5: EVALUATING THE LEARNED POLICY")
print("=" * 70)

print("""
Let's see what strategy the trained agent prefers for each difficulty level.
A smart agent should:
- Use cheaper strategies for easy problems
- Use more reliable strategies for hard problems
""")

def evaluate(n_episodes=50):
    all_actions = {0: [0,0,0], 1: [0,0,0], 2: [0,0,0]}
    stats = {0: {"n":0,"acc":0,"cost":0},
             1: {"n":0,"acc":0,"cost":0},
             2: {"n":0,"acc":0,"cost":0}}

    for _ in range(n_episodes):
        _, info = run_episode(train=False)
        for step in info:
            d = step["difficulty"]
            a_idx = step["action"]
            all_actions[d][a_idx] += 1
            stats[d]["n"] += 1
            stats[d]["acc"] += 1 if step["correct"] else 0
            stats[d]["cost"] += step["cost"]

    diff_names = {0: "EASY", 1: "MEDIUM", 2: "HARD"}

    for d in [0, 1, 2]:
        if stats[d]["n"] == 0:
            continue
        n = stats[d]["n"]
        print(f"\n{diff_names[d]} problems (difficulty {d}):")
        print(f"  Action counts [fast, deep, tool]: {all_actions[d]}")
        print(f"  Accuracy: {stats[d]['acc']/n:.1%}")
        print(f"  Avg cost: {stats[d]['cost']/n:.2f}")

print("\nPolicy behavior by difficulty level:")
print("-" * 40)
evaluate()

# ============================================================================
# PART 6: EXAMPLE INFERENCE
# ============================================================================
print("\n" + "=" * 70)
print("PART 6: EXAMPLE - WATCHING THE AGENT THINK")
print("=" * 70)

print("\nLet's see how the trained agent handles a hard problem: 47 * 18")
print("-" * 40)

a, b, op = 47, 18, '*'
state = encode_state(a, b, op, MAX_BUDGET, 0.3, None)

with torch.no_grad():
    logits = policy(state)
    probs = torch.softmax(logits, dim=0)
    act = int(torch.argmax(logits).item())

print(f"\nTask: {a} {op} {b}")
print(f"\nAction probabilities:")
print(f"  fast: {probs[0]:.1%}")
print(f"  deep: {probs[1]:.1%}")
print(f"  tool: {probs[2]:.1%}")
print(f"\nChosen strategy: {ACTION_NAMES[act].upper()}")

if act == 1:
    pred, cost = deep_chain_of_thought(a, b, op, verbose=True)
elif act == 0:
    pred, cost = fast_heuristic(a, b, op)
else:
    pred, cost = tool_solver(a, b, op)

print(f"\nResult: {pred}")
print(f"True answer: {true_answer(a, b, op)}")
print(f"Correct: {'YES' if pred == true_answer(a, b, op) else 'NO'}")
print(f"Cost used: {cost}")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 70)
print("SUMMARY: KEY TAKEAWAYS")
print("=" * 70)

print("""
1. META-COGNITION: The AI learns to "think about how to think"
   - It allocates computational resources based on task difficulty

2. TRADE-OFFS: Every reasoning strategy has costs and benefits
   - Fast = cheap but error-prone
   - Deep = accurate but expensive
   - Tool = reliable but highest cost

3. REINFORCEMENT LEARNING: The agent learns from experience
   - Rewards for correct answers
   - Penalties for computational cost
   - Budget constraints force efficient allocation

4. REAL-WORLD APPLICATIONS:
   - LLMs choosing between quick responses vs deep reasoning
   - Systems deciding when to call external APIs/tools
   - Resource-constrained AI that must budget computation

This is the core idea behind "System 1 vs System 2" thinking in AI!
""")

print("=" * 70)
print("Tutorial complete! Feel free to modify and experiment.")
print("=" * 70)
