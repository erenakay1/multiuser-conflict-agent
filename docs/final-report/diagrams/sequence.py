"""Sequence diagram of one session with a cross-user conflict (drawn with matplotlib).

Run: uv run python docs/final-report/diagrams/sequence.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ACTORS = [
    "User A",
    "User B",
    "Episode",
    "PlannerAgent",
    "Constraint\nExtractor",
    "Conflict\nDetector",
    "Coordination\nStrategy",
    "VenueDB",
]
# (from, to, label, dashed)
STEPS: list[tuple[int, int, str, bool]] = [
    (0, 2, 'message: "Friday, Dec 4"', False),
    (2, 3, "on_message(session, message)", False),
    (3, 4, "extract(message)", False),
    (4, 3, "constraints", True),
    (3, 5, "detect(session)", False),
    (5, 3, "[] (no conflict)", True),
    (3, 6, "resolve(session, [])", False),
    (6, 3, "Action: PROCEED", True),
    (1, 2, 'message: "Saturday, Dec 5"', False),
    (2, 3, "on_message(session, message)", False),
    (3, 4, "extract(message)", False),
    (4, 3, "constraints", True),
    (3, 5, "detect(session)", False),
    (5, 3, "[Conflict(direct)]", True),
    (3, 6, "resolve(session, conflicts)", False),
    (6, 3, "Action: ASK / PROPOSE / VOTE", True),
    (3, 2, "agent message (interruption)", True),
    (2, 0, "respond(action)", False),
    (0, 2, "reply", True),
    (2, 1, "respond(action)", False),
    (1, 2, "reply", True),
    (2, 3, "on_message(reply) for each reply", False),
    (3, 6, "resolve(session, conflicts)", False),
    (6, 3, "Action: APPLY_OVERRIDE (dropped ids)", True),
    (2, 3, "finalize(session)", False),
    (3, 7, "search venues, check availability", False),
    (7, 3, "candidates", True),
    (3, 2, "EventPlan", True),
    (2, 2, "task success, satisfaction → RunResult", False),
]

plt.rcParams.update(
    {"font.family": "serif", "font.serif": ["Times New Roman", "Times"], "font.size": 9}
)
fig, ax = plt.subplots(figsize=(9.2, 0.33 * len(STEPS) + 1.2))
xs = [k * 1.25 for k in range(len(ACTORS))]
top, step = 0.0, 0.5
bottom = -(len(STEPS) + 1) * step
for x, name in zip(xs, ACTORS, strict=True):
    ax.text(
        x,
        top + 0.45,
        name,
        ha="center",
        va="center",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#eef4fc", "ec": "#257de0", "lw": 0.9},
    )
    ax.plot([x, x], [top + 0.05, bottom], color="#888888", lw=0.7, ls=(0, (4, 3)), zorder=0)
for k, (a, b, label, dashed) in enumerate(STEPS, start=1):
    y = -k * step
    if a == b:
        ax.annotate(
            "",
            xy=(xs[a] + 0.02, y - 0.12),
            xytext=(xs[a] + 0.02, y + 0.12),
            arrowprops={
                "arrowstyle": "->",
                "lw": 0.9,
                "color": "#191919",
                "connectionstyle": "arc3,rad=-1.6",
            },
        )
        ax.text(
            xs[a] + 0.42,
            y,
            label,
            ha="left",
            va="center",
            fontsize=8.5,
            bbox={"fc": "white", "ec": "none", "pad": 0.6},
        )
        continue
    ax.annotate(
        "",
        xy=(xs[b], y),
        xytext=(xs[a], y),
        arrowprops={
            "arrowstyle": "->" if dashed else "-|>",
            "lw": 0.9,
            "color": "#191919",
            "ls": "--" if dashed else "-",
        },
    )
    ax.text(
        (xs[a] + xs[b]) / 2,
        y + 0.06,
        label,
        ha="center",
        va="bottom",
        fontsize=8.5,
        bbox={"fc": "white", "ec": "none", "pad": 0.6},
    )
ax.set_xlim(-0.7, xs[-1] + 0.9)
ax.set_ylim(bottom, top + 1.0)
ax.axis("off")
out = Path(__file__).with_name("sequence.png")
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
print(out)
