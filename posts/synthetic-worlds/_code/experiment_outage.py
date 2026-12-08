"""Experiment 1b: a support queue with an injected outage.

History simulation = a small discrete-event simulation: tickets arrive (baseline
Poisson traffic plus a burst caused by an outage), wait in a FIFO queue, and are
served by a team with fixed capacity. The world an agent sees is the state of
the queue at the snapshot time.

Independent + filter = every ticket field (creation day, cause, open/resolved,
refunded) sampled independently from its correct marginal in the simulated
world, then records that break per-record causal rules are rejected:
  - an outage-caused ticket created before the outage started
  - a refunded ticket that is still open

Run from this folder:  python experiment_outage.py
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "svg.fonttype": "none",
})
C = ["#3b6ea8", "#d17a22", "#5a9e5a"]

HORIZON = 30.0          # days; the agent is dropped in at t = 30
OUTAGE_START = 22.0
BASE_RATE = 20.0        # tickets/day, cause = "other"
BURST_PEAK = 150.0      # tickets/day at outage start, decaying
BURST_DECAY = 1.5       # days (e-folding)
CAPACITY = 26.0         # tickets/day the team can resolve
P_REFUND = {"other": 0.10, "outage": 0.60}


def poisson_process(rate_fn, rate_max, t0, t1):
    """Thinning for a non-homogeneous Poisson process."""
    t, out = t0, []
    while True:
        t += rng.exponential(1.0 / rate_max)
        if t >= t1:
            return np.array(out)
        if rng.random() < rate_fn(t) / rate_max:
            out.append(t)


def simulate_history():
    base = poisson_process(lambda t: BASE_RATE, BASE_RATE, 0.0, HORIZON)
    burst = poisson_process(lambda t: BURST_PEAK * np.exp(-(t - OUTAGE_START) / BURST_DECAY),
                            BURST_PEAK, OUTAGE_START, HORIZON)
    created = np.concatenate([base, burst])
    cause = np.array(["other"] * len(base) + ["outage"] * len(burst))
    order = np.argsort(created)
    created, cause = created[order], cause[order]
    # FIFO single queue, exponential service times with mean 1/CAPACITY
    done = np.empty_like(created)
    free_at = 0.0
    for i, t in enumerate(created):
        start = max(t, free_at)
        free_at = start + rng.exponential(1.0 / CAPACITY)
        done[i] = free_at
    resolved = done <= HORIZON
    refunded = resolved & (rng.random(len(created)) < np.vectorize(P_REFUND.get)(cause))
    return created, cause, resolved, refunded


created, cause, resolved, refunded = simulate_history()
N = len(created)
is_out = cause == "outage"

# independent sampling from correct marginals, then per-record causal filter
M = 20 * N
i_created = rng.choice(created, size=M, replace=True)
i_out = rng.random(M) < is_out.mean()
i_resolved = rng.random(M) < resolved.mean()
i_refunded = rng.random(M) < refunded.mean()
ok = ~(i_out & (i_created < OUTAGE_START)) & ~(i_refunded & ~i_resolved)
i_created, i_out, i_resolved, i_refunded = (a[ok] for a in (i_created, i_out, i_resolved, i_refunded))


def fifo_violation_rate(created, resolved, n_pairs=200_000):
    """Among random pairs where the earlier ticket is still open,
    how often has the later ticket already been resolved?"""
    a = rng.integers(0, len(created), n_pairs)
    b = rng.integers(0, len(created), n_pairs)
    earlier_open = (created[a] < created[b]) & ~resolved[a]
    return float((resolved[b] & earlier_open).sum() / max(1, earlier_open.sum()))


def open_share_by_day(created, resolved, edges):
    idx = np.digitize(created, edges) - 1
    return np.array([(~resolved[idx == k]).mean() if (idx == k).any() else np.nan
                     for k in range(len(edges) - 1)])


out = {
    "tickets_total": int(N),
    "outage_tickets": int(is_out.sum()),
    "open_at_snapshot": int((~resolved).sum()),
    "outage_share_of_open_backlog_history": round(float(is_out[~resolved].mean()), 3),
    "outage_share_of_open_backlog_filtered": round(float(i_out[~i_resolved].mean()), 3),
    "outage_tickets_refunded_history": int((refunded & is_out).sum()),
    "outage_tickets_still_open_history": int((~resolved & is_out).sum()),
    "open_share_created_before_day20_history": round(float((~resolved[created < 20]).mean()), 3),
    "open_share_created_before_day20_filtered": round(float((~i_resolved[i_created < 20]).mean()), 3),
    "record_acceptance_rate": round(float(ok.mean()), 3),
    "fifo_violation_rate_history": round(fifo_violation_rate(created, resolved), 3),
    "fifo_violation_rate_filtered": round(fifo_violation_rate(i_created, i_resolved), 3),
}
print(json.dumps(out, indent=2))
with open("results_outage.json", "w") as fh:
    json.dump(out, fh, indent=2)

# figure
edges = np.arange(0, HORIZON + 1, 1.0)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
ax = axes[0]
ax.hist([created[~is_out], created[is_out]], bins=edges, stacked=True,
        color=[C[0], C[1]], alpha=0.8, label=["other", "outage"])
ax.axvline(OUTAGE_START, color="k", lw=1, ls=":")
ax.text(OUTAGE_START - 0.3, ax.get_ylim()[1] * 0.92, "outage", ha="right", fontsize=8)
ax.set_xlabel("day ticket was created"); ax.set_ylabel("tickets per day")
ax.set_title("Simulated history (discrete-event)", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper left")

ax = axes[1]
mid = edges[:-1] + 0.5
ax.plot(mid, open_share_by_day(created, resolved, edges), color=C[0], lw=2, label="history simulation")
ax.plot(mid, open_share_by_day(i_created, i_resolved, edges), color=C[1], lw=2, label="independent + filter")
ax.axvline(OUTAGE_START, color="k", lw=1, ls=":")
ax.set_ylim(-0.03, 1.03)
ax.set_xlabel("day ticket was created"); ax.set_ylabel("share still open at t = 30")
ax.set_title("Which tickets are still waiting", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig("../figs/fig2_outage_queue.svg")
fig.savefig("../figs/fig2_outage_queue.png", dpi=160)
