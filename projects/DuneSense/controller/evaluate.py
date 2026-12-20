"""Repeatable controller comparison. These are simulations, not field trials."""
from collections import Counter
from dataclasses import replace
from math import cos, sin
import json
from random import Random

import pandas as pd

from config import CHARTS, METRICS, SEED, prepare_directories
from controller.survey import Survey
from controller.decision_engine import MODEL_POLICIES

POLICIES = ("range", "sensors", "ai")
CASES = ("normal", "reserve", "low_charge", "motor", "obstacle")


def scenario(seed, case, policy, replay):
    rng = Random(seed)
    drive = Survey(replay, policy)
    drive.tour()
    bot = drive.rover
    bot.x += rng.uniform(-5, 5)
    bot.y += rng.uniform(-5, 5)
    bot.theta += rng.uniform(-.1, .1)
    bot.charge = rng.uniform(.23, .26) if case == "reserve" else rng.uniform(.75, .95)
    event_tick = rng.randint(80, 300) if case in ("low_charge", "motor") else -1
    if case == "obstacle":
        distance = rng.uniform(48, 70)
        rock = (bot.x + distance*cos(bot.theta), bot.y + distance*sin(bot.theta), 16)
        bot.arena = replace(bot.arena, rocks=bot.arena.rocks + (rock,))
    if policy in MODEL_POLICIES:
        replay.layout(seed)
    row = dict(seed=seed, case=case, policy=policy, x0=bot.x, y0=bot.y,
               heading0=bot.theta, initial_charge=bot.charge, event_tick=event_tick)
    actions = Counter()
    peak = 0.
    energy_wh = 0.
    outcome = "timeout"
    for tick in range(1200):  # 60 simulated seconds
        if tick == event_tick:
            if case == "low_charge":
                bot.charge = .12
            else:
                bot.motor_fault = True
        before = bot.elapsed
        drive.tick()
        energy_wh += bot.power * (bot.elapsed - before) / 3600
        actions[drive.decision.reason] += 1
        peak = max(peak, bot.current)
        if bot.failure or bot.collision:
            outcome = bot.failure or "collision"
            break
        if drive.hold:
            outcome = "hold"
            break
        if not drive.touring:
            outcome = "undocked"
            if bot.docked and bot.left == bot.right == 0:
                outcome = "return" if drive.returning else "complete"
            break
    return dict(row, outcome=outcome, last_decision=drive.decision.reason,
                duration_s=round(bot.elapsed, 2), final_charge=bot.charge,
                peak_current_a=peak, energy_wh=energy_wh, collision=bot.collision, failure=bot.failure,
                actions=json.dumps(actions, sort_keys=True))


def compare(replay, policies=POLICIES):
    records = [scenario(SEED+i, CASES[i % len(CASES)], policy, replay)
               for i in range(50) for policy in policies]
    log = pd.DataFrame(records)
    return log, summarize(log, policies)


def summarize(log, policies=POLICIES):
    groups = log.groupby("seed")
    if (set(log.seed) != set(range(SEED, SEED+50)) or
            set(log.policy) != set(policies) or
            not (groups.policy.nunique().eq(len(policies)) & groups.size().eq(len(policies))).all()):
        raise ValueError("Expected 50 matched scenarios with each controller appearing once")
    for field in ("case", "initial_charge", "x0", "y0", "heading0", "event_tick"):
        if not groups[field].nunique().eq(1).all():
            raise ValueError(f"Unmatched scenario field: {field}")
    if not all(c == CASES[(s-SEED) % len(CASES)] for s, c in zip(log.seed, log.case)):
        raise ValueError("Scenario has the wrong case")
    for row in log.itertuples():
        actions = json.loads(row.actions)
        if sum(actions.values()) != round(row.duration_s * 20) or row.last_decision not in actions:
            raise ValueError(f"Invalid decision log for seed {row.seed}")
    summary = []
    for policy, rows in log.groupby("policy"):
        counts = rows.outcome.value_counts()
        stats = {label: int(counts.get(label, 0)) for label in
                 ("complete", "return", "hold", "stall", "brownout", "collision", "timeout", "undocked")}
        if sum(stats.values()) != len(rows):
            raise ValueError("Unexpected outcome")
        summary.append(dict(policy=policy, runs=len(rows), **stats,
                            docked=stats["complete"]+stats["return"],
                            contact_runs=int(rows.collision.sum()),
                            mean_peak_current_a=rows.peak_current_a.mean()))
    return pd.DataFrame(summary)


def verify_and_plot():
    """Recompute every summary row before drawing the comparison from saved logs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    log = pd.read_csv(METRICS / "survey_episodes.csv")
    actual = summarize(log)
    expected = pd.read_csv(METRICS / "survey_comparison.csv")
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-10, atol=1e-10)
    stats = actual.set_index("policy").loc[list(POLICIES)].copy()
    # A protective stop avoids failure but does not complete the mission.
    stats["survived"] = stats.runs - stats.stall - stats.brownout - stats.collision
    stats["survival_pct"] = 100 * stats.survived / stats.runs
    stats["normal_s"] = log.loc[log.case == "normal"].groupby("policy").duration_s.mean()
    stats.to_csv(METRICS / "ab_comparison.csv")
    fig, (ax, rate) = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True,
                                   gridspec_kw={"width_ratios": [3, 1]})
    fig.subplots_adjust(left=.21, right=.965, bottom=.28, top=.72, wspace=.09)
    colors = {"complete":"#00796c", "return":"#4873a2", "hold":"#efc379",
              "stall":"#b64b40", "brownout":"#714e8b", "collision":"#8e3737",
              "timeout":"#757575", "undocked":"#56606a"}
    names = ["Full survey", "Early return", "Protective stop", "Stall", "Brownout",
             "Collision", "Timeout", "Undocked"]
    start = 0
    for (key, color), name in zip(colors.items(), names):
        if stats[key].sum() == 0:
            continue
        bars = ax.barh(range(3), stats[key], left=start, height=.60, color=color, label=name)
        ax.bar_label(bars, labels=[str(n) if n else "" for n in stats[key]], label_type="center",
                     color="#43310e" if key == "hold" else "white", weight="bold", fontsize=12)
        start = start + stats[key]
    ax.set_yticks(range(3), ["Range only", "Range + electrical", "Sensors + CNN + MLP"])
    ax.invert_yaxis()
    ax.set_xlim(0, 50)
    ax.set_title("Outcome counts", loc="left", fontsize=11)
    rate.set_title("Survival", loc="left", fontsize=11)
    bars = rate.barh(range(3), stats.survival_pct, height=.60, color="#153c45")
    rate.bar_label(bars, fmt="%.0f%%", label_type="center", color="white", weight="bold")
    rate.set_xlim(0, 100)
    for a in (ax, rate):
        a.spines[:].set_visible(False)
        a.set_xticks([])
        a.tick_params(axis="y", length=0, pad=10)
    fig.text(.035,.90,"DuneSense   /   50 matched simulations per controller", fontsize=18,
             weight="bold", color="#153c45")
    fig.legend(loc="lower center", bbox_to_anchor=(.5,.13), ncol=4, frameon=False)
    fig.text(.5,.065,"Survival means no stall, brownout or collision. A protective stop counts as survival.",
             ha="center", fontsize=10, color="#425967")
    fig.savefig(CHARTS / "ab_survival_comparison.png", dpi=200)
    plt.close(fig)
    return stats


if __name__ == "__main__":
    from controller.replay import ModelReplay
    prepare_directories()
    log, summary = compare(ModelReplay())
    log.to_csv(METRICS / "survey_episodes.csv", index=False)
    summary.to_csv(METRICS / "survey_comparison.csv", index=False)
    verify_and_plot()
    print(summary.to_string(index=False))
    print(pd.crosstab([log.policy, log.case], log.outcome))
