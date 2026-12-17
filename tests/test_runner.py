from pathlib import Path

import pytest
import yaml
from pydantic import SecretStr

from mucon import runner
from mucon.config import AppConfig, ExperimentConfig, PathSettings
from mucon.env.event_planning import VenueDB
from mucon.llm.client import LLMClient, Provider
from mucon.schemas import RunResult
from tests.fakes import FakeOpenAI

ROOT = Path(__file__).resolve().parents[1]
NO_LLM = ["s0_naive", "s1_last_wins"]


@pytest.fixture(scope="module")
def db() -> VenueDB:
    return VenueDB.from_json(ROOT / "data/processed/venues.json")


def _cfg(**kw: object) -> ExperimentConfig:
    base: dict[str, object] = {
        "name": "t",
        "n_scenarios": 6,
        "strategies": NO_LLM,
        "detectors": ["oracle"],
    }
    return ExperimentConfig.model_validate(base | kw)


def _app(tmp_path: Path) -> AppConfig:
    return AppConfig(paths=PathSettings(results_dir=tmp_path))


def _llm(replies: list[str] | None = None) -> tuple[LLMClient, FakeOpenAI]:
    fake = FakeOpenAI(replies or [])
    return LLMClient(Provider.OLLAMA, "m", client=fake), fake


def test_strategy_labels_expand_s4() -> None:
    cfg = _cfg(strategies=["s0_naive", "s4_group_vote"], s4_methods=["majority", "borda"])
    assert runner.strategy_labels(cfg) == ["s0_naive", "s4_majority", "s4_borda"]
    with pytest.raises(ValueError):
        runner.strategy_labels(_cfg(strategies=["nope"]))


def test_build_strategy_s4_methods(db: VenueDB) -> None:
    llm, _ = _llm()
    app = AppConfig()
    assert runner.build_strategy("s4_borda", llm, app, db).method == "borda"  # type: ignore[attr-defined]
    assert runner.build_strategy("s4_majority", llm, app, db).method == "majority"  # type: ignore[attr-defined]
    assert runner.build_strategy("s3_compromise", llm, app, db).name == "s3_compromise"
    a, b = (runner.build_strategy("s2_hierarchy", llm, app, db) for _ in range(2))
    assert a is not b


def test_estimate_cost() -> None:
    free = runner.estimate_cost(_cfg())
    assert free["n_runs"] == 12 and free["n_calls_max"] == 0 and free["n_calls_expected"] == 0

    cfg = _cfg(strategies=["s0_naive", "s2_hierarchy", "s4_group_vote"], n_scenarios=40)
    est = runner.estimate_cost(cfg)
    assert est["n_runs"] == 120
    assert 0 < est["n_calls_expected"] < est["n_calls_max"]
    assert est["prompt_tokens_expected"] == est["n_calls_expected"] * 900
    assert 0 < runner.estimated_usd(cfg, est) < runner.estimated_usd(cfg, est, upper=True)

    extract = runner.estimate_cost(_cfg(gold_constraints=False))
    scenarios = runner.load_scenarios(_cfg())
    assert extract["n_calls_max"] == 2 * sum(len(sc.user_messages()) for sc in scenarios)


def test_make_results_dir_writes_config_without_keys(tmp_path: Path) -> None:
    app = _app(tmp_path)
    app.llm.deepinfra_api_key = SecretStr("secret-key")
    run_dir = runner.make_results_dir(_cfg(), app)
    assert run_dir.parent == tmp_path and run_dir.name.endswith("_t")
    text = (run_dir / "config.yaml").read_text(encoding="utf-8")
    saved = yaml.safe_load(text)
    assert saved["experiment"]["strategies"] == NO_LLM
    assert saved["app"]["seed"] == 42 and "api_key" not in text and "secret-key" not in text
    assert ExperimentConfig.model_validate(saved["experiment"]) == _cfg()


def test_run_experiment_saves_and_resumes(tmp_path: Path, db: VenueDB) -> None:
    cfg, app = _cfg(), _app(tmp_path)
    llm, fake = _llm()
    seen: list[RunResult] = []
    runs = runner.run_experiment(cfg, app, llm=llm, venue_db=db, on_result=seen.append)
    assert len(runs) == 12 and len(seen) == 12 and fake.calls == []
    assert all(r.error is None and r.experiment == "t" for r in runs)
    assert {r.strategy for r in runs} == set(NO_LLM)

    run_dir = runner.make_results_dir(cfg, app)
    assert runner.load_runs(run_dir / "runs.jsonl") == runs
    assert len((run_dir / "transcripts.jsonl").read_text().splitlines()) == 12
    summary = yaml.safe_load((run_dir / "summary.json").read_text())
    assert summary["n_runs"] == 12 and len(summary["results"]) == 2
    assert {"task_success", "min_satisfaction", "satisfaction_gap", "cost_usd"} <= set(
        summary["results"][0]
    )

    # yarıda kalmış deney: son 5 koşu silinir, yalnızca onlar yeniden koşulur
    lines = (run_dir / "runs.jsonl").read_text().splitlines()
    (run_dir / "runs.jsonl").write_text("\n".join(lines[:7]) + "\n")
    seen.clear()
    again = runner.run_experiment(cfg, app, llm=llm, venue_db=db, on_result=seen.append)
    assert len(again) == 12 and len(seen) == 5
    assert {r.run_id for r in again} == {r.run_id for r in runs}


def test_run_experiment_parallel_workers(tmp_path: Path) -> None:
    cfg = _cfg(n_scenarios=12, workers=4)
    app = _app(tmp_path)  # ollama istemcisi kurulur ama LLM'siz stratejilerde çağrılmaz
    runs = runner.run_experiment(cfg, app)
    assert len(runs) == 24 and len({r.run_id for r in runs}) == 24
    assert [r.scenario_id for r in runs] == sorted(r.scenario_id for r in runs)
    assert [r.strategy for r in runs[:2]] == NO_LLM
    serial = runner.run_experiment(_cfg(n_scenarios=12, name="serial"), app)
    assert [(r.scenario_id, r.strategy, r.task_success, r.user_satisfaction) for r in runs] == [
        (r.scenario_id, r.strategy, r.task_success, r.user_satisfaction) for r in serial
    ]


def test_run_experiment_s4_end_to_end(tmp_path: Path, db: VenueDB) -> None:
    cfg = _cfg(strategies=["s4_group_vote"], s4_methods=["majority", "borda"], n_scenarios=300)
    scenarios = [
        sc
        for sc in runner.load_scenarios(cfg)
        if sc.description.endswith("kind=direct") and len(sc.personas) >= 3
    ][:1]
    sc = scenarios[0]
    llm, fake = _llm(["VOTE: A", '{"constraints": []}'] * len(sc.personas))
    app = _app(tmp_path)
    strat = runner.build_strategy("s4_borda", llm, app, db)
    res = runner.run_single(
        sc,
        strat,
        runner.build_detector("oracle", llm, app, db, cfg),
        app_cfg=app,
        max_turns=cfg.max_turns,
        seed=cfg.seed,
        llm=llm,
        venue_db=db,
        label="s4_borda",
    )
    assert res.strategy == "s4_borda" and res.run_id == f"{sc.id}-s4_borda-oracle"
    assert res.error is None and res.task_success and res.n_interruptions == 1
    assert fake.replies == [] and res.usage.prompt_tokens == 10 * 2 * len(sc.personas)


def test_max_turns_stops_replies(tmp_path: Path, db: VenueDB) -> None:
    cfg = _cfg(n_scenarios=300)
    sc = next(
        s
        for s in runner.load_scenarios(cfg)
        if s.description.endswith("kind=direct") and len(s.personas) >= 3
    )
    llm, fake = _llm()
    app = _app(tmp_path)
    res = runner.run_single(
        sc,
        runner.build_strategy("s4_majority", llm, app, db),
        runner.build_detector("oracle", llm, app, db, cfg),
        app_cfg=app,
        max_turns=1,
        seed=1,
        llm=llm,
        venue_db=db,
    )
    assert res.error is None and fake.calls == []  # yanıt istenmedi


def test_analyze_runs(tmp_path: Path, db: VenueDB) -> None:
    cfg = _cfg(n_scenarios=40)
    llm, _ = _llm()
    runs = runner.run_experiment(cfg, _app(tmp_path), llm=llm, venue_db=db)
    df = runner.runs_frame(runs)
    assert len(df) == 80 and set(runner.RUN_METRICS) <= set(df.columns)
    assert df["graded_mean_satisfaction"].isna().all() and (df["kind"] == "unknown").all()
    metrics, tests = runner.analyze_runs(runs, cfg)
    assert list(metrics["strategy"]) == NO_LLM and (metrics["n"] == 40).all()
    assert len(tests) == len(runner.RUN_METRICS) - 2  # dereceli sütunlar yok
    assert {"detector", "metric", "a", "b", "p_value", "p_adjusted"} <= set(tests.columns)
    success = tests[tests.metric == "task_success"].iloc[0]
    s0, s1 = (float(metrics[metrics.strategy == s].task_success.iloc[0]) for s in NO_LLM)
    assert success.mean_a == pytest.approx(s0) and success.mean_b == pytest.approx(s1)

    scenarios = runner.load_scenarios(cfg)
    full = runner.runs_frame(runs, scenarios, db)
    assert set(full["kind"]) > {"direct"} and set(full["n_users"]) <= {2, 3, 4}
    # dereceli puan ikili puandan düşük olamaz
    assert (full["graded_mean_satisfaction"] >= full["mean_satisfaction"] - 1e-9).all()
    assert (full["graded_min_satisfaction"] <= full["graded_mean_satisfaction"] + 1e-9).all()
    metrics, tests = runner.analyze_runs(runs, cfg, scenarios=scenarios, venue_db=db)
    assert "graded_min_satisfaction" in metrics.columns
    assert len(tests) == len(runner.RUN_METRICS)
    by_kind = runner.breakdown(full, "kind")
    assert by_kind["n"].sum() == 80 and {"kind", "strategy", "task_success"} <= set(by_kind.columns)
