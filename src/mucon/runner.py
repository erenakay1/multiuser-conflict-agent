"""Deney döngüsü: (strateji × dedektör × senaryo) ızgarası.

Sonuçlar `results/<YYYY-MM-DD>_<deney>/` altına config kopyasıyla kaydedilir:
- `config.yaml`: deney config'i + proje config'i (API anahtarları yazılmaz),
- `runs.jsonl`: koşu başına bir `RunResult` (her koşudan sonra eklenir; yarıda kesilen deney
  aynı klasörde kaldığı yerden sürer),
- `transcripts.jsonl`: koşu başına oturum mesajları,
- `summary.json`: (strateji × dedektör) başına özet metrikler ve toplam maliyet.

S4, `s4_methods` içindeki her oylama yöntemi için ayrı bir strateji olarak koşulur
(`s4_majority`, `s4_borda`).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from statistics import mean
from typing import Any, Literal

import pandas as pd
import yaml

from mucon.agent.planner_agent import PlannerAgent
from mucon.config import PROJECT_ROOT, AppConfig, ExperimentConfig, load_deberta_config
from mucon.detect import DETECTORS
from mucon.detect.base import ConflictDetector
from mucon.env.event_planning import VenueDB, planning_window
from mucon.eval.metrics import cost, fairness_gap, fairness_min, graded_satisfaction
from mucon.extract.constraint_extractor import ConstraintExtractor
from mucon.llm.client import LLMClient
from mucon.schemas import ConflictType, Message, RunResult, Scenario, TokenUsage
from mucon.sim.episode import Episode
from mucon.sim.scenario_generator import ScenarioGenerator
from mucon.sim.simulated_user import SimulatedUser
from mucon.strategies import STRATEGIES
from mucon.strategies.base import CoordinationStrategy

# Çağrı başına ortalama token (H4–H6 DeepInfra koşularının ölçümü: ~900 girdi, ~60 çıktı)
EST_PROMPT_TOKENS_PER_CALL = 900
EST_COMPLETION_TOKENS_PER_CALL = 80

S4 = "s4_group_vote"
# Kullanıcıya dönen (kesintili) stratejiler: soru / öneri / oylama
ASKING = {"s2_hierarchy", "s3_compromise", S4}


def _abs(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _dates(app_cfg: AppConfig) -> list[str]:
    g = app_cfg.generation
    return planning_window(g.window_start, g.window_days)


# ------------------------------------------------------------------------------- kurulum


def strategy_labels(cfg: ExperimentConfig) -> list[str]:
    """Izgaradaki strateji etiketleri; S4 her oylama yöntemi için ayrı etiket alır."""
    unknown = [s for s in cfg.strategies if s not in STRATEGIES]
    if unknown:
        raise ValueError(f"bilinmeyen strateji: {unknown} ({', '.join(STRATEGIES)})")
    out: list[str] = []
    for s in cfg.strategies:
        out += [f"s4_{m}" for m in cfg.s4_methods] if s == S4 else [s]
    return list(dict.fromkeys(out))


def build_strategy(
    label: str, llm: LLMClient, app_cfg: AppConfig, venue_db: VenueDB
) -> CoordinationStrategy:
    """Etiketten yeni strateji örneği (stratejiler oturum durumu tutar: koşu başına bir tane)."""
    from mucon.strategies import CompromiseStrategy, GroupVoteStrategy

    if label == "s4_majority" or label == S4:
        return GroupVoteStrategy("majority")
    if label == "s4_borda":
        return GroupVoteStrategy("borda")
    if label == CompromiseStrategy.name:
        return CompromiseStrategy(llm, dates=_dates(app_cfg), seed=app_cfg.seed, venue_db=venue_db)
    return STRATEGIES[label]()


def build_detector(
    name: str, llm: LLMClient, app_cfg: AppConfig, venue_db: VenueDB, cfg: ExperimentConfig
) -> ConflictDetector:
    """Dedektör örneği (yapıcıları farklı olduğu için tek yerde kurulur)."""
    cls: Any = DETECTORS.get(name)
    if cls is None:
        raise ValueError(f"bilinmeyen dedektör: {name} ({', '.join(DETECTORS)})")
    if name == "oracle":
        return cls(venue_db)  # type: ignore[no-any-return]
    if name == "llm_zero_shot":
        return cls(llm)  # type: ignore[no-any-return]
    if name == "deberta":
        model = cfg.deberta_model
        if _abs(Path(model)).exists():  # yerel checkpoint
            model = str(_abs(Path(model)))
        return cls(model, threshold=cfg.deberta_threshold)  # type: ignore[no-any-return]
    return cls()  # type: ignore[no-any-return]


def load_scenarios(cfg: ExperimentConfig) -> list[Scenario]:
    """Deneyin senaryoları: klasör → (varsa) bölme kümesi → ilk `n_scenarios`."""
    scenarios = ScenarioGenerator.load(_abs(cfg.scenarios_dir))
    if cfg.split is not None:
        from mucon.detect.deberta import split_scenarios

        assert cfg.split_config is not None
        dc = load_deberta_config(_abs(cfg.split_config))
        keep = set(
            split_scenarios(
                ScenarioGenerator.load(_abs(dc.scenarios_dir)),
                seed=dc.seed,
                val_frac=dc.val_frac,
                test_frac=dc.test_frac,
            )[cfg.split]
        )
        scenarios = [sc for sc in scenarios if sc.id in keep]
    return scenarios[: cfg.n_scenarios]


def make_results_dir(cfg: ExperimentConfig, app_cfg: AppConfig) -> Path:
    """`results/<tarih>_<deney>/` klasörünü oluşturur ve config kopyasını yazar."""
    run_dir = _abs(app_cfg.paths.results_dir) / f"{date.today().isoformat()}_{cfg.name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    app = app_cfg.model_dump(mode="json")
    for key in [k for k in app["llm"] if k.endswith("api_key")]:
        del app["llm"][key]
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {"experiment": cfg.model_dump(mode="json"), "app": app},
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return run_dir


# ------------------------------------------------------------------------------- tahmin


def _has_cross_user_conflict(sc: Scenario) -> bool:
    return any(
        lb.has_conflict and lb.conflict_type != ConflictType.REVISION for lb in sc.gold_labels
    )


def estimate_cost(cfg: ExperimentConfig, scenarios: list[Scenario] | None = None) -> dict[str, int]:
    """Koşu öncesi tahmini LLM çağrı ve token sayısı (API koşusundan önce onay için).

    `n_calls_max` üst sınırdır: her senaryoda `max_interruptions` kesinti ve her kesintide tüm
    kullanıcıların yanıt verdiği varsayılır. `n_calls_expected` yalnızca altın etiketlere göre
    kullanıcılar arası çakışma içeren senaryolarda tek kesinti sayar. Token tahmini beklenen
    çağrı sayısı × çağrı başına ortalamadır (`EST_*_TOKENS_PER_CALL`). DeBERTa yereldir (0 çağrı).
    """
    scenarios = load_scenarios(cfg) if scenarios is None else scenarios
    labels = strategy_labels(cfg)
    n_calls_max = n_calls_expected = 0
    for sc in scenarios:
        n_msgs, n_users = len(sc.user_messages()), len(sc.personas)
        conflict = _has_cross_user_conflict(sc)
        for label in labels:
            asking = label in ASKING or label.startswith("s4_")
            for det in cfg.detectors:
                per_msg = (not cfg.gold_constraints) + (det == "llm_zero_shot")
                # yanıt başına: kullanıcı mesajı + kısıt çıkarma (+ LLM dedektörü)
                per_reply = 2 + (det == "llm_zero_shot")
                proposal = label == "s3_compromise"
                base = n_msgs * per_msg
                n_calls_max += base + asking * cfg.max_interruptions * (
                    n_users * per_reply + proposal
                )
                voters = n_users if label.startswith("s4_") else min(2, n_users)
                n_calls_expected += base + (asking and conflict) * (voters * per_reply + proposal)
    return {
        "n_runs": len(scenarios) * len(labels) * len(cfg.detectors),
        "n_calls_max": n_calls_max,
        "n_calls_expected": n_calls_expected,
        "prompt_tokens_expected": n_calls_expected * EST_PROMPT_TOKENS_PER_CALL,
        "completion_tokens_expected": n_calls_expected * EST_COMPLETION_TOKENS_PER_CALL,
    }


def estimated_usd(cfg: ExperimentConfig, estimate: dict[str, int], *, upper: bool = False) -> float:
    """Tahminin USD karşılığı (`upper` → üst sınır çağrı sayısıyla)."""
    scale = estimate["n_calls_max"] / max(estimate["n_calls_expected"], 1) if upper else 1.0
    usage = TokenUsage(
        prompt_tokens=round(estimate["prompt_tokens_expected"] * scale),
        completion_tokens=round(estimate["completion_tokens_expected"] * scale),
    )
    return cost(
        usage,
        usd_per_1k_prompt=cfg.usd_per_1m_prompt / 1000,
        usd_per_1k_completion=cfg.usd_per_1m_completion / 1000,
    )


# ------------------------------------------------------------------------------- koşu


def _run_episode(
    scenario: Scenario,
    strategy: CoordinationStrategy,
    detector: ConflictDetector,
    *,
    app_cfg: AppConfig,
    llm: LLMClient,
    venue_db: VenueDB,
    max_turns: int,
    seed: int,
    max_interruptions: int,
    gold_constraints: bool,
    experiment: str,
    label: str,
) -> tuple[RunResult, list[Message]]:
    extractor = ConstraintExtractor(llm, dates=_dates(app_cfg), seed=seed)
    agent = PlannerAgent(llm, extractor, detector, strategy, venue_db)
    users = [SimulatedUser(p, llm, seed=seed, venue_db=venue_db) for p in scenario.personas]
    episode = Episode(
        scenario,
        agent,
        users,
        venue_db,
        gold_constraints=gold_constraints,
        max_interruptions=max_interruptions,
        max_turns=max_turns,
    )
    result = episode.run(
        run_id=f"{scenario.id}-{label}-{detector.name}", experiment=experiment, seed=seed
    )
    return result.model_copy(update={"strategy": label}), episode.session.messages


def run_single(
    scenario: Scenario,
    strategy: CoordinationStrategy,
    detector: ConflictDetector,
    *,
    app_cfg: AppConfig,
    max_turns: int,
    seed: int,
    llm: LLMClient | None = None,
    venue_db: VenueDB | None = None,
    max_interruptions: int = 2,
    gold_constraints: bool = True,
    experiment: str = "single",
    label: str | None = None,
) -> RunResult:
    """Tek senaryoyu simüle kullanıcılarla uçtan uca koşar.

    `llm` verilmezse config'ten geliştirme modeli, `venue_db` verilmezse config'teki dosya
    kullanılır. Strateji ve dedektör LLM kullanıyorsa aynı `llm` ile kurulmuş olmalıdır
    (token sayımı için). `label`, sonuçtaki strateji adını değiştirir (S4 yöntemleri).
    """
    result, _ = _run_episode(
        scenario,
        strategy,
        detector,
        app_cfg=app_cfg,
        llm=llm or LLMClient.from_config(app_cfg),
        venue_db=venue_db or VenueDB.from_json(_abs(app_cfg.paths.venue_db)),
        max_turns=max_turns,
        seed=seed,
        max_interruptions=max_interruptions,
        gold_constraints=gold_constraints,
        experiment=experiment,
        label=label or strategy.name,
    )
    return result


def summarize(runs: list[RunResult], cfg: ExperimentConfig) -> list[dict[str, Any]]:
    """(strateji × dedektör) başına özet metrikler.

    Memnuniyet metrikleri plan üretilen koşular üzerinden, diğerleri tüm koşular üzerinden
    ortalanır.
    """
    rows: list[dict[str, Any]] = []
    for strat, det in dict.fromkeys((r.strategy, r.detector) for r in runs):
        rs = [r for r in runs if r.strategy == strat and r.detector == det]
        sats = [r.user_satisfaction for r in rs if r.user_satisfaction]
        usage = TokenUsage(
            prompt_tokens=sum(r.usage.prompt_tokens for r in rs),
            completion_tokens=sum(r.usage.completion_tokens for r in rs),
        )
        rows.append(
            {
                "strategy": strat,
                "detector": det,
                "n": len(rs),
                "task_success": mean(r.task_success for r in rs),
                "mean_satisfaction": mean(mean(s.values()) for s in sats) if sats else 0.0,
                "min_satisfaction": mean(fairness_min(s) for s in sats) if sats else 0.0,
                "satisfaction_gap": mean(fairness_gap(s) for s in sats) if sats else 0.0,
                "interruptions": mean(r.n_interruptions for r in rs),
                "turns": mean(r.n_turns for r in rs),
                "latency_s": mean(r.latency_s for r in rs),
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "cost_usd": cost(
                    usage,
                    usd_per_1k_prompt=cfg.usd_per_1m_prompt / 1000,
                    usd_per_1k_completion=cfg.usd_per_1m_completion / 1000,
                ),
                "errors": sum(r.error is not None for r in rs),
            }
        )
    return rows


def sort_runs(
    runs: list[RunResult], cfg: ExperimentConfig, scenarios: list[Scenario]
) -> list[RunResult]:
    """Koşuları (senaryo, dedektör, strateji) ızgara sırasına dizer (paralel koşu sırasızdır)."""
    order = {sc.id: k for k, sc in enumerate(scenarios)}
    labels = strategy_labels(cfg)
    rank = {(d, s): k for k, (d, s) in enumerate((d, s) for d in cfg.detectors for s in labels)}
    return sorted(
        runs,
        key=lambda r: (order.get(r.scenario_id, len(order)), rank.get((r.detector, r.strategy), 0)),
    )


def load_runs(path: Path) -> list[RunResult]:
    """`runs.jsonl` → RunResult listesi (dosya yoksa boş)."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [RunResult.model_validate_json(line) for line in lines if line.strip()]


def run_experiment(
    cfg: ExperimentConfig,
    app_cfg: AppConfig,
    *,
    llm: LLMClient | None = None,
    venue_db: VenueDB | None = None,
    on_result: Callable[[RunResult], None] | None = None,
) -> list[RunResult]:
    """Izgaradaki tüm kombinasyonları koşar ve sonuçları kaydeder.

    Aynı gün aynı adla yarıda kalmış bir deney varsa bitmiş koşular (run_id) atlanır.
    Hatalı bitmiş koşular (`error` dolu) yeniden denenmez; yeniden koşmak için klasörü silin.
    `cfg.workers > 1` iken senaryolar paralel koşar: her işçi kendi LLM istemcisini ve
    dedektörlerini kurar (token sayımı istemci başına tutulduğu için), sonuçlar bitiş sırasıyla
    yazılır. `llm` ve `venue_db` testler içindir; `llm` verilirse tek işçi kullanılır.
    """
    labels = strategy_labels(cfg)
    scenarios = load_scenarios(cfg)
    db = venue_db or VenueDB.from_json(_abs(app_cfg.paths.venue_db))
    workers = 1 if llm is not None else min(cfg.workers, max(len(scenarios), 1))

    run_dir = make_results_dir(cfg, app_cfg)
    runs_path, transcripts_path = run_dir / "runs.jsonl", run_dir / "transcripts.jsonl"
    runs = load_runs(runs_path)
    done = {r.run_id for r in runs}
    n_resumed = len(runs)
    lock = threading.Lock()
    clients: list[LLMClient] = []

    with (
        runs_path.open("a", encoding="utf-8") as f_runs,
        transcripts_path.open("a", encoding="utf-8") as f_tr,
    ):

        def save(result: RunResult, messages: list[Message]) -> None:
            with lock:
                runs.append(result)
                f_runs.write(result.model_dump_json() + "\n")
                f_runs.flush()
                f_tr.write(
                    json.dumps(
                        {
                            "run_id": result.run_id,
                            "messages": [m.model_dump(mode="json") for m in messages],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                f_tr.flush()
                if on_result is not None:
                    on_result(result)

        def work(chunk: list[Scenario]) -> None:
            client = llm or LLMClient.from_config(app_cfg, experiment=cfg.use_experiment_model)
            with lock:
                clients.append(client)
            detectors = [build_detector(n, client, app_cfg, db, cfg) for n in cfg.detectors]
            for sc in chunk:
                for detector in detectors:
                    for label in labels:
                        if f"{sc.id}-{label}-{detector.name}" in done:
                            continue
                        result, messages = _run_episode(
                            sc,
                            build_strategy(label, client, app_cfg, db),
                            detector,
                            app_cfg=app_cfg,
                            llm=client,
                            venue_db=db,
                            max_turns=cfg.max_turns,
                            seed=cfg.seed,
                            max_interruptions=cfg.max_interruptions,
                            gold_constraints=cfg.gold_constraints,
                            experiment=cfg.name,
                            label=label,
                        )
                        save(result, messages)

        if workers == 1:
            work(scenarios)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for future in [pool.submit(work, scenarios[k::workers]) for k in range(workers)]:
                    future.result()

    runs = sort_runs(runs, cfg, scenarios)
    results = summarize(runs, cfg)
    summary = {
        "experiment": cfg.name,
        "model": clients[0].model,
        "provider": str(clients[0].provider),
        "gold_constraints": cfg.gold_constraints,
        "n_scenarios": len(scenarios),
        "n_runs": len(runs),
        "n_runs_resumed": n_resumed,
        "n_calls_this_session": sum(c.n_calls for c in clients),
        "cost_usd": sum(r["cost_usd"] for r in results),
        "results": results,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return runs


# ------------------------------------------------------------------------------- analiz

RUN_METRICS = [
    "task_success",
    "mean_satisfaction",
    "min_satisfaction",
    "satisfaction_gap",
    "graded_mean_satisfaction",
    "graded_min_satisfaction",
    "n_interruptions",
    "n_turns",
]


def scenario_kind(sc: Scenario) -> str:
    """Senaryo türü (üretecin açıklamasındaki `kind=`): direct, range, indirect, revision, ..."""
    return sc.description.split("kind=")[-1].strip() if "kind=" in sc.description else "unknown"


def runs_frame(
    runs: list[RunResult],
    scenarios: list[Scenario] | None = None,
    venue_db: VenueDB | None = None,
) -> pd.DataFrame:
    """Koşu başına bir satır: kimlik sütunları + `RUN_METRICS` (istatistik testleri için).

    Plan üretilemeyen koşularda memnuniyet sütunları NaN'dır. `scenarios` verilirse senaryo
    türü (`kind`) ve kullanıcı sayısı (`n_users`) eklenir; `venue_db` de verilirse dereceli
    memnuniyet kaydedilmiş plandan hesaplanır (verilmezse o sütunlar NaN).
    """
    nan = float("nan")
    by_id = {sc.id: sc for sc in scenarios or []}
    rows: list[dict[str, Any]] = []
    for r in runs:
        s = r.user_satisfaction
        sc = by_id.get(r.scenario_id)
        graded: dict[str, float] = {}
        if sc is not None and venue_db is not None and r.plan is not None:
            graded = {
                p.user.id: graded_satisfaction(r.plan, p.hidden_preferences, venue_db)
                for p in sc.personas
            }
        rows.append(
            {
                "scenario_id": r.scenario_id,
                "strategy": r.strategy,
                "detector": r.detector,
                "kind": scenario_kind(sc) if sc is not None else "unknown",
                "n_users": len(sc.personas) if sc is not None else len(s),
                "task_success": float(r.task_success),
                "mean_satisfaction": mean(s.values()) if s else nan,
                "min_satisfaction": fairness_min(s) if s else nan,
                "satisfaction_gap": fairness_gap(s) if s else nan,
                "graded_mean_satisfaction": mean(graded.values()) if graded else nan,
                "graded_min_satisfaction": fairness_min(graded) if graded else nan,
                "n_interruptions": r.n_interruptions,
                "n_turns": r.n_turns,
            }
        )
    return pd.DataFrame(rows)


def breakdown(df: pd.DataFrame, by: str, metrics: list[str] | None = None) -> pd.DataFrame:
    """(dedektör, `by`, strateji) başına ortalamalar ve koşu sayısı (ör. `by="kind"`)."""
    metrics = metrics or RUN_METRICS
    out = df.groupby(["detector", by, "strategy"], sort=False)[metrics].mean()
    out.insert(0, "n", df.groupby(["detector", by, "strategy"], sort=False).size())
    return out.reset_index().sort_values(["detector", by], kind="stable").reset_index(drop=True)


def analyze_runs(
    runs: list[RunResult],
    cfg: ExperimentConfig,
    *,
    correction: Literal["holm", "bonferroni", "none"] = "holm",
    scenarios: list[Scenario] | None = None,
    venue_db: VenueDB | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(özet tablo, Wilcoxon tablosu). Stratejiler her dedektör içinde ayrı karşılaştırılır;
    düzeltme her (dedektör, metrik) ailesi içinde uygulanır. `scenarios` ve `venue_db`
    verilirse özet tabloya dereceli memnuniyet sütunları da eklenir."""
    from mucon.eval.stats import pairwise_wilcoxon

    df = runs_frame(runs, scenarios, venue_db)
    tests: list[pd.DataFrame] = []
    for det in dict.fromkeys(df["detector"]) if not df.empty else []:
        sub = df[df["detector"] == det]
        if sub["strategy"].nunique() < 2:
            continue
        for metric in RUN_METRICS:
            if sub[metric].isna().all():
                continue
            t = pairwise_wilcoxon(sub, metric, correction=correction)
            t.insert(0, "metric", metric)
            t.insert(0, "detector", det)
            tests.append(t)
    metrics = pd.DataFrame(summarize(runs, cfg))
    if not df.empty and not df["graded_mean_satisfaction"].isna().all():
        graded = (
            df.groupby(["strategy", "detector"], sort=False)[
                ["graded_mean_satisfaction", "graded_min_satisfaction"]
            ]
            .mean()
            .reset_index()
        )
        metrics = metrics.merge(graded, on=["strategy", "detector"], how="left")
    return metrics, pd.concat(tests, ignore_index=True) if tests else pd.DataFrame()
