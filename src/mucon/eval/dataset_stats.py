"""Veri seti istatistikleri: senaryo türleri, kullanıcı/mesaj sayıları, kısıt dağılımları."""

from __future__ import annotations

from collections import Counter
from statistics import mean

from mucon.schemas import ConflictLabel, Scenario, Strength


def scenario_kind(sc: Scenario) -> str:
    """Üretecin senaryo türü (açıklamadaki `kind=`), yoksa 'unknown'."""
    return sc.description.split("kind=")[1] if "kind=" in sc.description else "unknown"


def dataset_stats(scenarios: list[Scenario], labels: list[ConflictLabel]) -> dict[str, object]:
    """Özet istatistikler (JSON'a yazılabilir sözlük)."""
    msgs = [len(sc.user_messages()) for sc in scenarios]
    cons = [c for sc in scenarios for c in sc.gold_constraints]
    positives = [lb for lb in labels if lb.has_conflict]
    return {
        "n_scenarios": len(scenarios),
        "n_messages": sum(msgs),
        "messages_per_scenario": {"mean": mean(msgs), "min": min(msgs), "max": max(msgs)},
        "n_message_pairs": len(labels),
        "n_conflict_pairs": len(positives),
        "conflict_pair_rate": len(positives) / len(labels) if labels else 0.0,
        "scenario_kinds": dict(sorted(Counter(scenario_kind(sc) for sc in scenarios).items())),
        "conflicts_by_type": dict(
            sorted(Counter(lb.conflict_type.value for lb in positives if lb.conflict_type).items())
        ),
        "users_per_scenario": dict(sorted(Counter(len(sc.personas) for sc in scenarios).items())),
        "constraint_types": dict(Counter(c.type.value for c in cons).most_common()),
        "operators": dict(Counter(c.operator.value for c in cons).most_common()),
        "soft_constraints": sum(c.strength == Strength.SOFT for c in cons),
        "annotators": dict(Counter(lb.annotator for lb in labels)),
    }


def stats_markdown(stats: dict[str, object]) -> str:
    """İstatistiklerin rapora kopyalanabilir Markdown tablosu."""

    def fmt(d: object) -> str:
        return ", ".join(f"{k}: {v}" for k, v in d.items()) if isinstance(d, dict) else str(d)

    m = stats["messages_per_scenario"]
    assert isinstance(m, dict)
    rows = [
        ("Scenarios", stats["n_scenarios"]),
        ("Messages", f"{stats['n_messages']} (mean {m['mean']:.2f}, {m['min']}–{m['max']})"),
        ("Message pairs", stats["n_message_pairs"]),
        ("Conflict pairs", f"{stats['n_conflict_pairs']} ({stats['conflict_pair_rate']:.1%})"),
        ("Scenario kinds", fmt(stats["scenario_kinds"])),
        ("Conflicts by type", fmt(stats["conflicts_by_type"])),
        ("Users per scenario", fmt(stats["users_per_scenario"])),
        ("Constraint attributes", fmt(stats["constraint_types"])),
        ("Operators", fmt(stats["operators"])),
        ("Soft constraints", stats["soft_constraints"]),
        ("Label source", fmt(stats["annotators"])),
    ]
    return "| Statistic | Value |\n|---|---|\n" + "".join(f"| {a} | {b} |\n" for a, b in rows)
