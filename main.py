"""
Reinforcement Learning for Student Retention

My research question:
Can a reinforcement learning agent learn when and how to support at-risk
students, using only information known after semester 1, and does a Deep
Q-Network (DQN) reduce dropout more than tabular Q-learning when the support
budget is limited?

What this script does:
1. I load the Kaggle dataset and remove the columns that leak the future.
2. I train a supervised dropout-risk model so the simulation is based on real data.
3. I build a simulated advisor environment on top of the real students.
4. I train two RL agents: tabular Q-learning and a Deep Q-Network (DQN).
5. I compare them with three baselines: no help, random and rule-based.
6. I test robustness (weak, base and strong help effects) and fairness by group.

AI use declaration:
I drafted the structure of this script with help from Claude (Anthropic). I then
checked it, ran it and adapted it myself.

I only use NumPy, pandas, scikit-learn, SciPy and matplotlib. I wrote the DQN
neural network from scratch in NumPy, so no deep learning library is needed.
"""

import os
import random
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, roc_curve)

# Settings I can change

CSV_PATH = "student_dropout.csv"   # path to my Kaggle CSV file
OUT_DIR = "results"                # my tables and figures are saved here
SHOW_PLOTS = False                 # I set this to True if I want plots to pop up
QUICK = False                      # I set this to True for a fast test run

SEEDS = [0, 1, 2, 3, 4]            # I repeat training with different random seeds
SENS_SEEDS = [0, 1, 2]             # I use fewer seeds for the weak and strong scenarios
N_EP_Q = 40000                     # training episodes for Q-learning
N_EP_DQN = 15000                   # training episodes for the DQN
if QUICK:
    SEEDS, SENS_SEEDS, N_EP_Q, N_EP_DQN = [0, 1], [0], 4000, 1500

# Simulation settings
N_CHECKINS = 4                     # the advisor can act 4 times per student
BUDGET = 2                         # maximum cost units per student
ACTION_NAMES = ["No help", "Academic support", "Financial support", "Wellbeing support"]
ACTION_COST = np.array([0, 1, 2, 1])             # cost of each action
ACTION_POWER = np.array([0.0, 1.0, 1.5, 1.0])    # financial help costs more but is stronger
COST_WEIGHT = 0.5                  # reward penalty for each cost unit
SCENARIOS = {"weak": 0.20, "base": 0.35, "strong": 0.50}   # biggest risk cut from one action
REPEAT_DECAY = 0.5                 # repeating the same help works half as well each time

# Learning settings
GAMMA = 0.95                       # how much the agent cares about future rewards
Q_ALPHA = 0.1                      # learning rate for Q-learning

os.makedirs(OUT_DIR, exist_ok=True)


def set_seed(seed):
    # I fix the random seeds so my results can be repeated
    random.seed(seed)
    np.random.seed(seed)


# 1. Load the data and remove leakage
df = pd.read_csv(CSV_PATH).reset_index(drop=True)
print("Data shape:", df.shape, "| missing values:", int(df.isna().sum().sum()))
print("Dropout rate: %.3f" % df["dropout"].mean())

# I remove these columns because they only exist after the moment I want to help, or they are just labels. Keeping them would leak the answer to the models.
LEAK_COLS = ["sem2_gpa", "final_gpa"]
DROP_COLS = ["student_id", "dropout"] + LEAK_COLS
y = df["dropout"].astype(int).values
X_all = df.drop(columns=DROP_COLS)

# I split the students once, so every experiment uses the same train and test students
idx_all = np.arange(len(df))
train_idx, test_idx = train_test_split(idx_all, test_size=0.2, stratify=y, random_state=42)

# 2. Supervised dropout-risk model
# This gives every student a risk number between 0 and 1. The RL agent then tries to lower this number by choosing help actions.

num_cols = X_all.select_dtypes("number").columns.tolist()
cat_cols = X_all.select_dtypes(exclude="number").columns.tolist()
pre = ColumnTransformer([("n", StandardScaler(), num_cols),
                         ("c", OneHotEncoder(handle_unknown="ignore"), cat_cols)])
candidates = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
best_name, best_auc, best_pipe = None, -1, None
for name, model in candidates.items():
    pipe = Pipeline([("pre", pre), ("clf", model)])
    oof = cross_val_predict(pipe, X_all.iloc[train_idx], y[train_idx], cv=cv,
                            method="predict_proba")[:, 1]
    auc = roc_auc_score(y[train_idx], oof)
    print("Risk model %-20s cross-validated AUC = %.3f" % (name, auc))
    if auc > best_auc:
        best_name, best_auc, best_pipe, best_oof = name, auc, pipe, oof

print("Chosen risk model:", best_name)

# For training students I use out-of-fold predictions, so the model cannot
# "remember" the students it is scoring.
risk0 = np.zeros(len(df))
risk0[train_idx] = best_oof
best_pipe.fit(X_all.iloc[train_idx], y[train_idx])
risk0[test_idx] = best_pipe.predict_proba(X_all.iloc[test_idx])[:, 1]

p_test = risk0[test_idx]
risk_metrics = {
    "model": best_name,
    "test_ROC_AUC": roc_auc_score(y[test_idx], p_test),
    "test_PR_AUC": average_precision_score(y[test_idx], p_test),
    "test_Brier": brier_score_loss(y[test_idx], p_test),
}
print("Risk model test metrics:",
      {k: (round(v, 3) if not isinstance(v, str) else v) for k, v in risk_metrics.items()})
pd.DataFrame([risk_metrics]).to_csv(f"{OUT_DIR}/risk_model_metrics.csv", index=False)

fpr, tpr, _ = roc_curve(y[test_idx], p_test)
plt.figure(figsize=(4.5, 4))
plt.plot(fpr, tpr, label=f"{best_name} (AUC={risk_metrics['test_ROC_AUC']:.2f})")
plt.plot([0, 1], [0, 1], "k--", lw=0.8)
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("Dropout risk model (test set)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig1_risk_roc.png", dpi=200)
if SHOW_PLOTS:
    plt.show()
plt.close()

# 3. State features and needs
# The state is what the agent can see, and I only use semester 1 information.
# The needs say how much each student could benefit from each type of help
# (0 to 1). These need formulas are my own assumptions and I explain them in
# the methodology.

STATE_COLS = ["sem1_gpa", "sem1_credits_passed_pct", "attendance_pct", "study_hours_week",
              "lms_logins_week", "stress_index", "part_time_job_hours", "financial_aid_usd_k",
              "tuition_debt", "scholarship", "first_generation", "high_school_gpa",
              "admission_score"]
scaler = StandardScaler().fit(df.loc[train_idx, STATE_COLS])
S_all = np.clip(scaler.transform(df[STATE_COLS]), -4, 4)

need_acad = 0.5 * np.clip((3.0 - df["sem1_gpa"]) / 2.0, 0, 1) + \
            0.5 * np.clip((80 - df["sem1_credits_passed_pct"]) / 40.0, 0, 1)
need_fin = 0.6 * df["tuition_debt"] + 0.4 * np.clip((5 - df["financial_aid_usd_k"]) / 5.0, 0, 1)
need_well = np.clip((df["stress_index"] - 4) / 5.0, 0, 1)
NEEDS_all = np.vstack([need_acad, need_fin, need_well]).T.astype(float)  # columns match actions 1, 2, 3

STATE_DIM = S_all.shape[1] + 3 + 3   # features + needs + [risk, steps left, budget left]
N_ACTIONS = 4


# 4. The simulated advisor environment

class RetentionEnv:
    """One episode is one student with N_CHECKINS check-ins.
    At each check-in the agent picks a help action. The help lowers the
    student's dropout risk by an amount that depends on how much they need it.
    Reward = 20 * (risk drop) - COST_WEIGHT * cost.
    If I add up all the steps, this matches the idea of +10 for staying and
    -10 for dropping out, written as an expected value.
    """

    def __init__(self, strength):
        self.strength = strength

    def reset(self, i):
        self.i = i
        self.risk = float(risk0[i])
        self.step_no = 0
        self.budget_left = BUDGET
        self.uses = np.zeros(3)
        return self.obs()

    def valid_mask(self):
        # 1 means the agent can afford this action
        return (ACTION_COST <= self.budget_left).astype(float)

    def step(self, a):
        if ACTION_COST[a] > self.budget_left:   # if it cannot afford it, it does nothing
            a = 0
        old = self.risk
        if a > 0:
            k = a - 1
            cut = self.strength * ACTION_POWER[a] * NEEDS_all[self.i, k] * (REPEAT_DECAY ** self.uses[k])
            self.risk = old * (1 - min(cut, 0.8))
            self.uses[k] += 1
        self.budget_left -= ACTION_COST[a]
        self.step_no += 1
        reward = 20.0 * (old - self.risk) - COST_WEIGHT * ACTION_COST[a]
        return reward, self.step_no >= N_CHECKINS, a

    def obs(self):
        # the full state that the DQN sees
        return np.concatenate([S_all[self.i], NEEDS_all[self.i],
                               [self.risk, 1 - self.step_no / N_CHECKINS, self.budget_left / BUDGET]])

    def discrete_state(self):
        # the simplified state that the Q-table uses (risk level, biggest need,
        # check-in number and budget left)
        rb = int(np.digitize(self.risk, [0.10, 0.20, 0.35, 0.50]))    # 0 to 4
        nd = NEEDS_all[self.i]
        top = 0 if nd.max() < 0.3 else 1 + int(np.argmax(nd))          # 0 to 3
        return ((rb * 4 + top) * N_CHECKINS + self.step_no) * (BUDGET + 1) + int(self.budget_left)


N_DISCRETE = 5 * 4 * N_CHECKINS * (BUDGET + 1)


# 5. Agent 1: tabular Q-learning
# Update rule: Q(s,a) = Q(s,a) + alpha * (r + gamma * max Q(s',a') - Q(s,a))

def epsilon(ep, n_ep):
    # I explore a lot at the start and then mostly use what the agent has learned
    return max(0.05, 1.0 - ep / (0.7 * n_ep))


def train_q_learning(env, n_ep, seed):
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_DISCRETE, N_ACTIONS))
    returns = np.zeros(n_ep)
    for ep in range(n_ep):
        env.reset(int(rng.choice(train_idx)))
        s, G = env.discrete_state(), 0.0
        while True:
            mask = env.valid_mask()
            if rng.random() < epsilon(ep, n_ep):
                a = int(rng.choice(np.flatnonzero(mask)))                 # explore
            else:
                a = int(np.argmax(np.where(mask > 0, Q[s], -1e9)))        # use what I learned
            r, done, a = env.step(a)
            s2 = env.discrete_state()
            if done:
                target = r
            else:
                target = r + GAMMA * np.max(np.where(env.valid_mask() > 0, Q[s2], -1e9))
            Q[s, a] += Q_ALPHA * (target - Q[s, a])
            G += r
            s = s2
            if done:
                break
        returns[ep] = G
    return Q, returns


# 6. Agent 2: Deep Q-Network (DQN)
# I use experience replay, a target network and epsilon-greedy exploration.
# I wrote the neural network in NumPy, including the backpropagation.

class MLP:
    """Small neural network: input, 64 neurons, 64 neurons, 4 Q-values.
    It uses ReLU and I train it with the Adam optimiser."""

    def __init__(self, n_in, n_out, rng, hidden=64, lr=1e-3):
        sizes = [n_in, hidden, hidden, n_out]
        self.W = [rng.normal(0, np.sqrt(2.0 / sizes[k]), (sizes[k], sizes[k + 1])) for k in range(3)]
        self.b = [np.zeros(sizes[k + 1]) for k in range(3)]
        self.lr, self.t = lr, 0
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]

    def forward(self, x, cache=False):
        h1 = np.maximum(0, x @ self.W[0] + self.b[0])
        h2 = np.maximum(0, h1 @ self.W[1] + self.b[1])
        q = h2 @ self.W[2] + self.b[2]
        return (q, (x, h1, h2)) if cache else q

    def train_step(self, x, actions, targets):
        q, (x, h1, h2) = self.forward(x, cache=True)
        n = len(x)
        err = q[np.arange(n), actions] - targets
        dq = np.zeros_like(q)
        dq[np.arange(n), actions] = np.clip(err, -1, 1) / n    # Huber-style gradient
        # backpropagation, layer by layer
        gW2 = h2.T @ dq
        gb2 = dq.sum(0)
        d2 = (dq @ self.W[2].T) * (h2 > 0)
        gW1 = h1.T @ d2
        gb1 = d2.sum(0)
        d1 = (d2 @ self.W[1].T) * (h1 > 0)
        gW0 = x.T @ d1
        gb0 = d1.sum(0)
        grads_W, grads_b = [gW0, gW1, gW2], [gb0, gb1, gb2]
        # Adam update
        self.t += 1
        for k in range(3):
            for p, g, m, v in ((self.W, grads_W, self.mW, self.vW),
                               (self.b, grads_b, self.mb, self.vb)):
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
                m_hat = m[k] / (1 - 0.9 ** self.t)
                v_hat = v[k] / (1 - 0.999 ** self.t)
                p[k] -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return float(np.mean(err ** 2))

    def copy_from(self, other):
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]


REWARD_SCALE = 0.1   # I shrink the rewards so the neural network trains in a stable way


def train_dqn(env, n_ep, seed, buffer_size=50000, batch=64, target_every=500, start_after=1000):
    rng = np.random.default_rng(seed)
    net = MLP(STATE_DIM, N_ACTIONS, rng)
    target_net = MLP(STATE_DIM, N_ACTIONS, rng)
    target_net.copy_from(net)

    # replay memory: it stores past experiences so I can learn from random samples
    B_s = np.zeros((buffer_size, STATE_DIM))
    B_s2 = np.zeros((buffer_size, STATE_DIM))
    B_a = np.zeros(buffer_size, dtype=int)
    B_r = np.zeros(buffer_size)
    B_d = np.zeros(buffer_size)
    B_m2 = np.zeros((buffer_size, N_ACTIONS))
    count, steps = 0, 0
    returns = np.zeros(n_ep)

    for ep in range(n_ep):
        s = env.reset(int(rng.choice(train_idx)))
        G = 0.0
        while True:
            mask = env.valid_mask()
            if rng.random() < epsilon(ep, n_ep):
                a = int(rng.choice(np.flatnonzero(mask)))
            else:
                a = int(np.argmax(np.where(mask > 0, net.forward(s[None])[0], -1e9)))
            r, done, a = env.step(a)
            s2 = env.obs()

            j = count % buffer_size
            B_s[j], B_a[j], B_r[j] = s, a, r * REWARD_SCALE
            B_s2[j], B_d[j], B_m2[j] = s2, float(done), env.valid_mask()
            count += 1
            steps += 1
            G += r
            s = s2

            if count >= start_after:
                ids = rng.integers(0, min(count, buffer_size), batch)
                q_next = target_net.forward(B_s2[ids])
                q_next = np.where(B_m2[ids] > 0, q_next, -1e9).max(1)
                targets = B_r[ids] + GAMMA * (1 - B_d[ids]) * q_next
                net.train_step(B_s[ids], B_a[ids], targets)
                if steps % target_every == 0:
                    target_net.copy_from(net)    # I update the target network now and then
            if done:
                break
        returns[ep] = G
    return net, returns


# 7. Policies and evaluation
# I test every policy on students the agents never trained on.

def policy_none(env, rng):
    return 0


def policy_random(env, rng):
    return int(rng.choice(np.flatnonzero(env.valid_mask())))


def policy_rule(env, rng, threshold=0.40):
    # My rule-based baseline: if the risk is high, give the help the student needs most
    if env.risk < threshold:
        return 0
    k = int(np.argmax(NEEDS_all[env.i]))
    if NEEDS_all[env.i, k] < 0.3 or ACTION_COST[k + 1] > env.budget_left:
        return 0
    return k + 1


def make_q_policy(Q):
    return lambda env, rng: int(np.argmax(np.where(env.valid_mask() > 0, Q[env.discrete_state()], -1e9)))


def make_dqn_policy(net):
    return lambda env, rng: int(np.argmax(np.where(env.valid_mask() > 0,
                                                   net.forward(env.obs()[None])[0], -1e9)))


def evaluate(env, policy, seed):
    # I run one policy once for every test student and record what happened
    rng = np.random.default_rng(seed)
    rows = []
    for i in test_idx:
        env.reset(int(i))
        r0_i, total_r, cost, used = env.risk, 0.0, 0, np.zeros(N_ACTIONS)
        while True:
            a = policy(env, rng)
            r, done, a = env.step(a)
            total_r += r
            cost += ACTION_COST[a]
            used[a] += 1
            if done:
                break
        rows.append([int(i), r0_i, env.risk, total_r, cost, *used])
    return pd.DataFrame(rows, columns=["idx", "risk_start", "risk_end", "reward", "cost",
                                       "n_none", "n_academic", "n_financial", "n_wellbeing"])


def summarise(res):
    # the measures I report in the results section
    drop_prevented = (res["risk_start"] - res["risk_end"]).sum()
    return {
        "expected_dropout_rate": res["risk_end"].mean(),
        "dropout_reduction_pp": 100 * (res["risk_start"].mean() - res["risk_end"].mean()),
        "mean_reward": res["reward"].mean(),
        "mean_cost": res["cost"].mean(),
        "cost_per_dropout_prevented": res["cost"].sum() / drop_prevented if drop_prevented > 1e-9 else np.nan,
        "share_students_helped": (res["cost"] > 0).mean(),
    }


# 8. Run the experiments

def run_scenario(strength, seeds, keep_details=False):
    env = RetentionEnv(strength)
    records, details, curves = [], {}, {}
    for seed in seeds:
        set_seed(seed)
        t0 = time.time()
        Q, q_ret = train_q_learning(env, N_EP_Q, seed)
        net, d_ret = train_dqn(env, N_EP_DQN, seed)
        print(f"   seed {seed}: trained both agents in {time.time() - t0:.0f}s")
        policies = {"No help": policy_none, "Random": policy_random, "Rule-based": policy_rule,
                    "Q-learning": make_q_policy(Q), "DQN": make_dqn_policy(net)}
        for name, pol in policies.items():
            res = evaluate(env, pol, seed)
            records.append({"policy": name, "seed": seed, **summarise(res)})
            if keep_details and seed == seeds[0]:
                details[name] = res
        if keep_details and seed == seeds[0]:
            curves = {"Q-learning": q_ret, "DQN": d_ret}
    return pd.DataFrame(records), details, curves


def mean_std_table(rec):
    order = ["No help", "Random", "Rule-based", "Q-learning", "DQN"]
    g = rec.groupby("policy")
    mean = g.mean(numeric_only=True).drop(columns="seed")
    std = g.std(numeric_only=True).drop(columns="seed")
    out = pd.DataFrame(index=order)
    for c in mean.columns:
        out[c] = [f"{mean.loc[p, c]:.3f} ± {std.loc[p, c]:.3f}" if not np.isnan(std.loc[p, c])
                  else f"{mean.loc[p, c]:.3f}" for p in order]
    return out, mean.loc[order], std.loc[order].fillna(0)


print("\nMain experiment (base help strength)")
base_rec, details, curves = run_scenario(SCENARIOS["base"], SEEDS, keep_details=True)
base_rec.to_csv(f"{OUT_DIR}/main_results_all_seeds.csv", index=False)
table, mean_t, std_t = mean_std_table(base_rec)
table.to_csv(f"{OUT_DIR}/table_main_results.csv")
print("\nMain results (mean ± std over seeds, test students only):")
print(table.to_string())
print("\nStarting expected dropout rate on test students: %.3f" % risk0[test_idx].mean())

# Sensitivity test: I check if the conclusions still hold when the help is weaker or stronger
print("\nSensitivity test: weaker and stronger help effects")
sens_rows = []
for sc, strength in SCENARIOS.items():
    print(f" scenario: {sc} (strength={strength})")
    if sc == "base":
        rec = base_rec[base_rec.seed.isin(SENS_SEEDS)]
    else:
        rec = run_scenario(strength, SENS_SEEDS)[0]
    sens_rows.append(rec.assign(scenario=sc))
sens = pd.concat(sens_rows)
sens.to_csv(f"{OUT_DIR}/sensitivity_all_seeds.csv", index=False)
sens_sum = sens.groupby(["scenario", "policy"])["expected_dropout_rate"].agg(["mean", "std"]).round(4)
sens_sum.to_csv(f"{OUT_DIR}/table_sensitivity.csv")
print(sens_sum.to_string())

# Paired t-test: is DQN really different from Q-learning across the seeds?
a = base_rec[base_rec.policy == "DQN"].sort_values("seed")["expected_dropout_rate"].values
b = base_rec[base_rec.policy == "Q-learning"].sort_values("seed")["expected_dropout_rate"].values
if len(a) > 2:
    t_stat, p_val = stats.ttest_rel(a, b)
    print(f"\nPaired t-test DQN vs Q-learning (dropout rate): t={t_stat:.2f}, p={p_val:.3f}")

# 9. Fairness check
# I look at who gets helped, using the seed 0 policies in the base scenario.

test_df = df.loc[test_idx].copy()
test_df["age_group"] = np.where(test_df["age_at_enrollment"] >= 23, "23+", "under 23")
fair_rows = []
for pol in ["Rule-based", "Q-learning", "DQN"]:
    res = details[pol].set_index("idx")
    for col in ["international", "first_generation", "scholarship", "gender", "age_group"]:
        for val, grp in res.join(test_df[[col]]).groupby(col):
            fair_rows.append({"policy": pol, "group": f"{col}={val}", "n": len(grp),
                              "start_risk": grp.risk_start.mean(),
                              "risk_reduction_pp": 100 * (grp.risk_start - grp.risk_end).mean(),
                              "mean_cost": grp.cost.mean(),
                              "share_helped": (grp.cost > 0).mean()})
fair = pd.DataFrame(fair_rows).round(3)
fair.to_csv(f"{OUT_DIR}/table_fairness.csv", index=False)
print("\nFairness table (DQN):")
print(fair[fair.policy == "DQN"].to_string(index=False))

# 10. Figures

order = ["No help", "Random", "Rule-based", "Q-learning", "DQN"]
colors = ["#999999", "#bbbbbb", "#e0a030", "#4c78a8", "#d1495b"]

# Figure 2: learning curves
plt.figure(figsize=(6, 4))
for name, ret in curves.items():
    w = max(1, len(ret) // 50)
    plt.plot(np.convolve(ret, np.ones(w) / w, mode="valid"), label=name)
plt.xlabel("Training episode")
plt.ylabel("Average reward per student (smoothed)")
plt.title("Learning curves (seed %d)" % SEEDS[0])
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig2_learning_curves.png", dpi=200)
if SHOW_PLOTS:
    plt.show()
plt.close()

# Figure 3: dropout rate for each policy
plt.figure(figsize=(6, 4))
plt.bar(order, mean_t["expected_dropout_rate"] * 100, yerr=std_t["expected_dropout_rate"] * 100,
        color=colors, capsize=4)
plt.ylabel("Expected dropout rate (%)")
plt.title("Dropout rate after each policy (lower is better)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig3_dropout_by_policy.png", dpi=200)
if SHOW_PLOTS:
    plt.show()
plt.close()

# Figure 4: which actions each policy chooses
mix = pd.DataFrame({p: details[p][["n_none", "n_academic", "n_financial", "n_wellbeing"]].mean()
                    for p in order}).T
mix.columns = ACTION_NAMES
mix.plot(kind="bar", stacked=True, figsize=(7, 4.2))
plt.ylabel("Average actions per student")
plt.title("What each policy chooses to do")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig4_action_mix.png", dpi=200)
if SHOW_PLOTS:
    plt.show()
plt.close()
mix.round(3).to_csv(f"{OUT_DIR}/table_action_mix.csv")

# Figure 5: sensitivity to help strength
plt.figure(figsize=(6.5, 4))
width = 0.16
for k, p in enumerate(order):
    m = [sens_sum.loc[(sc, p), "mean"] * 100 for sc in SCENARIOS]
    plt.bar(np.arange(3) + k * width, m, width, label=p, color=colors[k])
plt.xticks(np.arange(3) + 2 * width, [f"{s}\n({v})" for s, v in SCENARIOS.items()])
plt.ylabel("Expected dropout rate (%)")
plt.title("Robustness to help strength")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig5_sensitivity.png", dpi=200)
if SHOW_PLOTS:
    plt.show()
plt.close()

print(f"\nDone. Tables and figures are saved in '{OUT_DIR}/'.")