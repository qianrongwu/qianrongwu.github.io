"""Toy experiments for "Synthetic Worlds, Not Synthetic Samples".

Experiment 1: building a starting world by (a) sampling records independently from
their marginals and rejecting inconsistent ones, vs (b) simulating the history that
produced them. Shows the selection effect of post-hoc consistency filtering.

Experiment 2: the verifier as a measurement instrument. Rejection sampling and
pass-rate (mixed-group) filtering with an imperfect verifier; how much of the
accepted positive signal is false positives, as a function of task difficulty.

Pure NumPy + matplotlib. Runs in a few seconds.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
OUT = {}

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "svg.fonttype": "none",
})
C = ["#3b6ea8", "#d17a22", "#5a9e5a", "#8a5aa8"]

# ---------------------------------------------------------------------------
# Experiment 1: history simulation vs independent sampling + consistency filter
# ---------------------------------------------------------------------------
# Order lifecycle (a Markov chain). Each terminal state maps to a record with
# five fields: shipped, delivered, return_requested, returned, refunded.
TRANSITIONS = {
    "placed": [("shipped", 0.92), ("cancelled", 0.08)],
    "shipped": [("delivered", 0.95), ("lost", 0.05)],
    "delivered": [("kept", 0.75), ("return_requested", 0.25)],
    "return_requested": [("returned", 0.8), ("return_rejected", 0.2)],
    "returned": [("refunded", 0.85), ("refund_pending", 0.15)],
    "lost": [("refunded_lost", 0.7), ("claim_open", 0.3)],
}
# record fields: (shipped, delivered, return_requested, returned, refunded)
RECORD = {
    "cancelled":       (0, 0, 0, 0, 0),
    "kept":            (1, 1, 0, 0, 0),
    "return_rejected": (1, 1, 1, 0, 0),
    "refund_pending":  (1, 1, 1, 1, 0),
    "refunded":        (1, 1, 1, 1, 1),
    "claim_open":      (1, 0, 0, 0, 0),
    "refunded_lost":   (1, 0, 0, 0, 1),
}
# number of lifecycle transitions needed to reach each terminal state
DEPTH = {"cancelled": 1, "kept": 3, "return_rejected": 4, "refund_pending": 5,
         "refunded": 5, "claim_open": 3, "refunded_lost": 3}
VALID = {v: k for k, v in RECORD.items()}  # the tuples a real history can produce


def simulate_order():
    s = "placed"
    while s in TRANSITIONS:
        nxt, p = zip(*TRANSITIONS[s])
        s = nxt[rng.choice(len(nxt), p=p)]
    return s


def sample_n_orders(size):
    return np.minimum(1 + rng.poisson(3.0, size=size), 15)

N_WORLDS = 200_000
n_target = sample_n_orders(N_WORLDS)

# (b) history simulation: every world is consistent by construction
hist_states = [simulate_order() for _ in range(200_000)]
hist_records = np.array([RECORD[s] for s in hist_states])
marginals = hist_records.mean(axis=0)  # per-field marginal rates
state_names = list(RECORD)
true_state_share = {s: hist_states.count(s) / len(hist_states) for s in state_names}

# (a) independent sampling of each field from its marginal, then filter
def independent_order(k):
    return (rng.random((k, 5)) < marginals).astype(int)

per_order_valid = []
indep_states = []
for _ in range(200_000 // 1000):
    recs = independent_order(1000)
    for r in map(tuple, recs):
        ok = r in VALID
        per_order_valid.append(ok)
        if ok:
            indep_states.append(VALID[r])
q = float(np.mean(per_order_valid))
indep_state_share = {s: indep_states.count(s) / len(indep_states) for s in state_names}

# world-level filter: a world survives only if all n orders are valid
keep_world = rng.random(N_WORLDS) < q ** n_target
n_filtered = n_target[keep_world]

deep = [s for s in state_names if DEPTH[s] >= 5]
OUT["exp1"] = {
    "field_marginals": dict(zip(["shipped", "delivered", "return_requested", "returned", "refunded"],
                                 np.round(marginals, 3).tolist())),
    "per_order_valid_rate": round(q, 3),
    "world_acceptance_rate": round(float(keep_world.mean()), 4),
    "mean_orders_target": round(float(n_target.mean()), 2),
    "mean_orders_filtered": round(float(n_filtered.mean()), 2),
    "share_worlds_ge6_orders_target": round(float((n_target >= 6).mean()), 3),
    "share_worlds_ge6_orders_filtered": round(float((n_filtered >= 6).mean()), 3),
    "true_state_share": {k: round(v, 3) for k, v in true_state_share.items()},
    "filtered_state_share": {k: round(v, 3) for k, v in indep_state_share.items()},
    "deep_state_share_true": round(sum(true_state_share[s] for s in deep), 3),
    "deep_state_share_filtered": round(sum(indep_state_share[s] for s in deep), 3),
}

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
bins = np.arange(1, 17) - 0.5
ax = axes[0]
ax.hist(n_target, bins=bins, density=True, alpha=0.55, color=C[0], label="history simulation (= target)")
ax.hist(n_filtered, bins=bins, density=True, histtype="step", lw=2, color=C[1], label="independent + filter")
ax.set_xlabel("orders per account"); ax.set_ylabel("share of worlds")
ax.set_title("Which worlds survive", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axes[1]
order = sorted(state_names, key=lambda s: (DEPTH[s], s))
x = np.arange(len(order))
ax.bar(x - 0.2, [true_state_share[s] for s in order], 0.4, color=C[0], alpha=0.7, label="history simulation")
ax.bar(x + 0.2, [indep_state_share[s] for s in order], 0.4, color=C[1], alpha=0.8, label="independent + filter")
ax.set_xticks(x); ax.set_xticklabels([f"{s}\n(d={DEPTH[s]})" for s in order], rotation=40, ha="right", fontsize=7.5)
ax.set_ylabel("share of valid orders")
ax.set_title("Which order states survive", fontsize=10)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("../figs/fig1_world_construction.svg")
fig.savefig("../figs/fig1_world_construction.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------------------
# Experiment 2: verifier as a measurement instrument
# ---------------------------------------------------------------------------
TPR = 0.95
FPRS = [0.01, 0.05, 0.10]

# (i) analytic precision of the accepted set under rejection sampling
p = np.logspace(-3, 0, 400)
def precision(p, fpr, tpr=TPR):
    return tpr * p / (tpr * p + fpr * (1 - p))

OUT["exp2_precision_at"] = {
    f"fpr={f}": {f"p={pp}": round(float(precision(pp, f)), 3) for pp in [0.02, 0.05, 0.2, 0.5]}
    for f in FPRS
}

# (ii) group-based filtering (keep tasks whose G rollouts have mixed rewards)
N_TASKS, G = 200_000, 8
p_task = rng.beta(0.6, 1.4, size=N_TASKS)  # many hard tasks, some easy
succ = rng.random((N_TASKS, G)) < p_task[:, None]
bins_p = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 1.0]
labels = ["<2%", "2–5%", "5–10%", "10–20%", "20–40%", ">40%"]
res = {}
for f in FPRS:
    noise = rng.random((N_TASKS, G))
    reward = np.where(succ, noise < TPR, noise < f)
    k = reward.sum(1)
    kept = (k > 0) & (k < G)
    false_pos = (reward & ~succ).sum(1)
    true_pos = (reward & succ).sum(1)
    row = []
    for lo, hi in zip(bins_p[:-1], bins_p[1:]):
        m = kept & (p_task >= lo) & (p_task < hi)
        fp_share = false_pos[m].sum() / max(1, (false_pos[m] + true_pos[m]).sum())
        row.append((fp_share, m.sum() / max(1, kept.sum())))
    # tasks kept where every positive reward is a false positive
    all_false = kept & (true_pos == 0)
    res[f] = {
        "kept_share_of_tasks": round(float(kept.mean()), 3),
        "fp_share_of_positive_rewards_in_kept": round(float(false_pos[kept].sum() / (false_pos[kept] + true_pos[kept]).sum()), 3),
        "kept_tasks_with_no_true_success": round(float(all_false.sum() / kept.sum()), 3),
        "by_difficulty": {lab: {"fp_share": round(float(a), 3), "share_of_kept": round(float(b), 3)}
                          for lab, (a, b) in zip(labels, row)},
    }
OUT["exp2_group_filter"] = res

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
ax = axes[0]
for f, c in zip(FPRS, C):
    ax.plot(p, precision(p, f), color=c, lw=2, label=f"FPR = {f:.2f}")
ax.set_xscale("log"); ax.set_xlim(1e-3, 1)
ax.set_xlabel("policy success rate on the task, p (log)")
ax.set_ylabel("precision of accepted trajectories")
ax.set_title("Rejection sampling (TPR = 0.95)", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axes[1]
x = np.arange(len(labels)); w = 0.26
for i, (f, c) in enumerate(zip(FPRS, C)):
    vals = [res[f]["by_difficulty"][lab]["fp_share"] for lab in labels]
    ax.bar(x + (i - 1) * w, vals, w, color=c, alpha=0.85, label=f"FPR = {f:.2f}")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_xlabel("true success rate of kept task")
ax.set_ylabel("share of positive rewards that are false")
ax.set_title(f"Mixed-group filter, G = {G}", fontsize=10)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("../figs/fig3_verifier_precision.svg")
fig.savefig("../figs/fig3_verifier_precision.png", dpi=160)
plt.close(fig)

with open("results.json", "w") as fh:
    json.dump(OUT, fh, indent=2)
print(json.dumps(OUT, indent=2))
