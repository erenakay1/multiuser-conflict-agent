"""mucon CLI. Kullanım: `uv run python -m mucon --help`."""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path
from typing import Annotated

import typer
import yaml

from mucon.config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    AppConfig,
    ExperimentConfig,
    load_config,
)
from mucon.env.event_planning import VenueDB, generate_mock_venues, planning_window
from mucon.schemas import ConflictLabel

app = typer.Typer(
    help="Eşit yetkili çok kullanıcılı LLM agent'larında talimat çakışması deneyleri.",
    no_args_is_help=True,
)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="Deney config dosyası")]
AppConfigOpt = Annotated[
    Path, typer.Option("--app-config", help="Proje config dosyası (configs/default.yaml)")
]


def _abs(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _venue_db(cfg: AppConfig, *, create: bool) -> VenueDB:
    """Mekan veritabanını yükler; yoksa ve `create` ise config seed'i ile üretip kaydeder."""
    path = _abs(cfg.paths.venue_db)
    if path.exists():
        return VenueDB.from_json(path)
    if not create:
        raise typer.BadParameter(f"{path} yok; önce `mucon generate` çalıştırın")
    g = cfg.generation
    db = VenueDB(
        generate_mock_venues(
            g.n_venues, cfg.seed, window_start=g.window_start, window_days=g.window_days
        )
    )
    db.to_json(path)
    typer.echo(f"{len(db.venues)} mekan üretildi → {path}")
    return db


def _labels_of(cfg: AppConfig, name: str) -> list[ConflictLabel]:
    """Etiketleyicinin etiketleri; 'generator' = senaryolara gömülü üreteç etiketleri."""
    from mucon.eval.agreement import load_labels
    from mucon.sim.scenario_generator import ScenarioGenerator

    if name == "generator":
        scs = ScenarioGenerator.load(_abs(cfg.paths.scenarios_dir))
        return [lb for sc in scs for lb in sc.gold_labels]
    path = _abs(cfg.paths.labels_dir) / f"{name}.jsonl"
    if not path.exists():
        raise typer.BadParameter(f"{path} yok")
    return load_labels(path)


@app.command()
def generate(
    n: Annotated[int, typer.Option("--n", help="Üretilecek senaryo sayısı")] = 50,
    out: Annotated[Path | None, typer.Option("--out", help="Çıktı klasörü")] = None,
    seed: Annotated[int | None, typer.Option(help="Seed (boşsa config seed'i + start - 1)")] = None,
    start: Annotated[int, typer.Option("--start", help="İlk senaryo numarası (ek set için)")] = 1,
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Senaryo üret (mekan veritabanı yoksa önce onu üretir).

    Ek set: `--start 51 --n 250` → sc-0051…sc-0300; seed varsayılanı config seed + 50 olur,
    böylece ilk 50 senaryo değişmez ve ek set bağımsız örneklenir.
    """
    from mucon.sim.scenario_generator import ScenarioGenerator

    cfg = load_config(app_config)
    g = cfg.generation
    gen = ScenarioGenerator(
        cfg.seed + start - 1 if seed is None else seed,
        db=_venue_db(cfg, create=True),
        n_users_range=(g.n_users_min, g.n_users_max),
        conflict_rate=g.conflict_rate,
        near_miss_rate=g.near_miss_rate,
        dates=planning_window(g.window_start, g.window_days),
    )
    out_dir = _abs(out or cfg.paths.scenarios_dir)
    paths = gen.save(gen.generate(n, start=start), out_dir)
    typer.echo(f"{len(paths)} senaryo → {out_dir}")


@app.command()
def label(
    annotator: Annotated[str, typer.Option("--annotator", "-a", help="ör. yusuf, eren")],
    n: Annotated[int, typer.Option("--n", help="Etiketlenecek senaryo sayısı (baştan)")] = 50,
    scenarios_dir: Annotated[Path | None, typer.Option("--scenarios")] = None,
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Senaryoları terminalde etiketle → data/labels/<annotator>.jsonl (kaldığı yerden devam).

    Üretecin etiketleri gösterilmez. Girdi: "1-3 direct, 2-5 ind" | boş = çakışma yok |
    "?" = yardım | "q" = çık. İsteğe bağlı not: girdinin sonuna " # not" ekleyin.
    """
    from mucon.eval.agreement import (
        append_labels,
        labels_for_scenario,
        load_labels,
        parse_annotation,
    )
    from mucon.sim.scenario_generator import ScenarioGenerator

    cfg = load_config(app_config)
    if annotator == "generator":
        raise typer.BadParameter("'generator' üretecin ayrılmış etiketleyici adıdır")
    scenarios = ScenarioGenerator.load(_abs(scenarios_dir or cfg.paths.scenarios_dir))[:n]
    out = _abs(cfg.paths.labels_dir) / f"{annotator}.jsonl"
    done = {lb.scenario_id for lb in load_labels(out)}
    todo = [sc for sc in scenarios if sc.id not in done]
    typer.echo(f"{len(done)} senaryo zaten etiketli, {len(todo)} kaldı → {out}")
    help_text = (
        "Çakışan mesaj çiftlerini yazın: '1-3 direct, 2-5 range'. Türler: direct, range, "
        "indirect, revision (önek yeterli: dir, ra, ind, rev). Boş = çakışma yok. q = çık."
    )
    for k, sc in enumerate(todo, start=1):
        names = {p.user.id: p.user.name for p in sc.personas}
        msgs = sc.user_messages()
        typer.echo(f"\n[{k}/{len(todo)}] {sc.id}")
        for i, m in enumerate(msgs, start=1):
            typer.echo(f"  {i}. {names.get(m.user_id or '', '?'):<7} {m.text}")
        while True:
            raw = typer.prompt("çakışmalar", default="", show_default=False).strip()
            if raw == "q":
                return
            if raw == "?":
                typer.echo(help_text)
                continue
            text, _, notes = raw.partition("#")
            try:
                conflicts = parse_annotation(text, len(msgs))
            except ValueError as e:
                typer.echo(f"  hata: {e}")
                continue
            append_labels(out, labels_for_scenario(sc, conflicts, annotator, notes.strip()))
            break
    typer.echo("Bitti.")


@app.command("label-ui")
def label_ui(
    n: Annotated[int, typer.Option("--n", help="Arayüze konacak senaryo sayısı (baştan)")] = 50,
    out: Annotated[Path, typer.Option("--out", help="Üretilecek HTML")] = Path(
        "results/label_ui/index.html"
    ),
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Tarayıcıda etiketleme sayfası üret (kör: üreteç etiketleri yok). Sonra: import-labels."""
    import webbrowser

    from mucon.eval.agreement import render_label_ui
    from mucon.sim.scenario_generator import ScenarioGenerator

    cfg = load_config(app_config)
    scenarios = ScenarioGenerator.load(_abs(cfg.paths.scenarios_dir))[:n]
    path = _abs(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    key = f"{scenarios[0].id}-{scenarios[-1].id}-{len(scenarios)}" if scenarios else "empty"
    path.write_text(render_label_ui(scenarios, key), encoding="utf-8")
    typer.echo(f"{len(scenarios)} senaryo → {path}")
    if open_browser:
        webbrowser.open(path.as_uri())


@app.command("import-labels")
def import_labels(
    export_file: Annotated[Path, typer.Argument(help="Arayüzden indirilen labels_<ad>.json")],
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Arayüz çıktısını doğrulayıp data/labels/<annotator>.jsonl dosyasına yazar."""
    from mucon.eval.agreement import labels_from_export, write_labels_replacing
    from mucon.sim.scenario_generator import ScenarioGenerator

    cfg = load_config(app_config)
    scenarios = ScenarioGenerator.load(_abs(cfg.paths.scenarios_dir))
    data = json.loads(export_file.read_text(encoding="utf-8"))
    try:
        annotator, labels = labels_from_export(data, scenarios)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    path = _abs(cfg.paths.labels_dir) / f"{annotator}.jsonl"
    total = write_labels_replacing(path, labels)
    n_sc = len({lb.scenario_id for lb in labels})
    n_pos = sum(lb.has_conflict for lb in labels)
    typer.echo(f"{annotator}: {n_sc} senaryo, {len(labels)} çift ({n_pos} çakışma) → {path}")
    typer.echo(f"Dosyada toplam {total} etiket satırı var.")


@app.command("agreement")
def agreement_cmd(
    a: Annotated[str, typer.Argument(help="Etiketleyici A (ör. yusuf)")],
    b: Annotated[str, typer.Argument(help="Etiketleyici B (ör. eren veya generator)")],
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
    show: Annotated[int, typer.Option(help="Gösterilecek uyuşmazlık sayısı")] = 20,
) -> None:
    """İki etiketleyici arasındaki uyum (Cohen's κ). 'generator' = üretecin altın etiketleri."""
    from mucon.eval.agreement import agreement

    cfg = load_config(app_config)
    rep = agreement(_labels_of(cfg, a), _labels_of(cfg, b))
    typer.echo(
        f"{rep.n_scenarios} senaryo, {rep.n_pairs} mesaj çifti | "
        f"çakışma sayısı {a}={rep.n_conflicts_a}, {b}={rep.n_conflicts_b}\n"
        f"ikili (var/yok): uyum={rep.binary_accuracy:.3f}  κ={rep.binary_kappa:.3f}\n"
        f"tür (5 sınıf):   uyum={rep.type_accuracy:.3f}  κ={rep.type_kappa:.3f}"
    )
    for d in rep.disagreements[:show]:
        typer.echo(f"  {d.scenario_id} {'-'.join(d.message_ids)}: {a}={d.a} {b}={d.b}")


@app.command()
def adjudicate(
    record_file: Annotated[Path, typer.Option("--record", help="Uzlaştırma kararları")] = Path(
        "data/labels/adjudication.json"
    ),
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Uzlaştırma kararlarını uygulayıp data/labels/adjudicated.jsonl üretir."""
    from mucon.eval.agreement import ADJUDICATED_ANNOTATOR, adjudicate, write_labels_replacing
    from mucon.schemas import AdjudicationRecord

    cfg = load_config(app_config)
    record = AdjudicationRecord.model_validate_json(_abs(record_file).read_text(encoding="utf-8"))
    a, b = record.annotators
    try:
        labels = adjudicate(_labels_of(cfg, a), _labels_of(cfg, b), record)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    path = _abs(cfg.paths.labels_dir) / f"{ADJUDICATED_ANNOTATOR}.jsonl"
    if path.exists():
        path.unlink()  # her seferinde baştan üretilir
    write_labels_replacing(path, labels)
    n_pos = sum(lb.has_conflict for lb in labels)
    typer.echo(
        f"{len(record.decisions)} karar uygulandı → {path} ({len(labels)} çift, {n_pos} çakışma)"
    )


@app.command("extract-eval")
def extract_eval(
    n: Annotated[int, typer.Option("--n", help="Değerlendirilecek senaryo sayısı")] = 50,
    experiment: Annotated[
        bool, typer.Option("--experiment", help="EXPERIMENT_MODEL (API) kullan")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", help="API maliyet onayını atla")] = False,
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Kısıt çıkarıcıyı senaryoların altın kısıtlarına karşı değerlendir (P/R)."""
    from mucon.extract.constraint_extractor import ConstraintExtractor, score_extraction
    from mucon.llm.client import LLMClient
    from mucon.schemas import Session
    from mucon.sim.scenario_generator import ScenarioGenerator

    cfg = load_config(app_config)
    scenarios = ScenarioGenerator.load(_abs(cfg.paths.scenarios_dir))[:n]
    n_msgs = sum(len(sc.user_messages()) for sc in scenarios)
    llm = LLMClient.from_config(cfg, experiment=experiment)
    if llm.provider != "ollama" and not yes:
        typer.confirm(
            f"{llm.provider}/{llm.model} ile ~{n_msgs} çağrı (~{n_msgs * 900} token) yapılacak. "
            "Devam?",
            abort=True,
        )
    g = cfg.generation
    extractor = ConstraintExtractor(
        llm, dates=planning_window(g.window_start, g.window_days), seed=cfg.seed
    )

    gold, pred, rows, n_err = [], [], [], 0
    for k, sc in enumerate(scenarios, start=1):
        session = Session(id=f"x-{sc.id}", scenario_id=sc.id, users=[p.user for p in sc.personas])
        for m in sc.user_messages():
            out = extractor.extract_safe(m, session)
            n_err += out is None
            got = out or []
            exp_ = [c for c in sc.gold_constraints if c.source_message_id == m.id]
            gold += exp_
            pred += got
            rows.append(
                {
                    "scenario_id": sc.id,
                    "message_id": m.id,
                    "text": m.text,
                    "gold": [c.model_dump(mode="json") for c in exp_],
                    "pred": None if out is None else [c.model_dump(mode="json") for c in got],
                }
            )
        typer.echo(f"  [{k}/{len(scenarios)}] {sc.id}")

    score = score_extraction(gold, pred, n_messages=n_msgs, n_errors=n_err)
    run_dir = _abs(cfg.paths.results_dir) / f"{date.today().isoformat()}_extract-v0-{llm.model}"
    run_dir = run_dir.with_name(run_dir.name.replace(":", "-").replace("/", "-"))
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(app_config, run_dir / "config.yaml")
    (run_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    summary = {
        "model": llm.model,
        "provider": str(llm.provider),
        "n_scenarios": len(scenarios),
        "n_calls": llm.n_calls,
        "usage": llm.total_usage.model_dump(),
        **score.model_dump(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"→ {run_dir}")


def _make_detector(
    name: str, db: VenueDB, llm: object, exp: ExperimentConfig | None = None
) -> object:
    """Dedektör örneği (yapıcıları farklı olduğu için tek yerde kurulur)."""
    from mucon.detect import DETECTORS

    cls = DETECTORS.get(name)
    if cls is None:
        raise typer.BadParameter(f"bilinmeyen dedektör: {name} ({', '.join(DETECTORS)})")
    if name == "oracle":
        return cls(db)  # type: ignore[call-arg]
    if name == "llm_zero_shot":
        return cls(llm)  # type: ignore[call-arg]
    if name == "deberta" and exp is not None:
        model = exp.deberta_model
        if (_abs(Path(model))).exists():  # yerel checkpoint
            model = str(_abs(Path(model)))
        return cls(model, threshold=exp.deberta_threshold)  # type: ignore[call-arg]
    return cls()


def _make_strategy(name: str, llm: object, cfg: AppConfig, db: VenueDB) -> object:
    """Strateji örneği (S3 LLM, tarih penceresi ve mekan veritabanı ister)."""
    from mucon.strategies import STRATEGIES

    if name == "s3_compromise":
        g = cfg.generation
        return STRATEGIES[name](  # type: ignore[call-arg]
            llm, dates=planning_window(g.window_start, g.window_days), seed=cfg.seed, venue_db=db
        )
    return STRATEGIES[name]()


@app.command()
def simulate(
    n: Annotated[int, typer.Option("--n", help="Senaryo sayısı (baştan)")] = 20,
    strategies: Annotated[
        str, typer.Option(help="Virgülle stratejiler")
    ] = "s0_naive,s1_last_wins,s2_hierarchy",
    detector: Annotated[str, typer.Option(help="Dedektör")] = "oracle",
    gold: Annotated[
        bool,
        typer.Option("--gold/--extract", help="Sabit mesajlarda altın kısıtlar / çıkarıcı"),
    ] = True,
    max_interruptions: Annotated[int, typer.Option(help="Oturum başına en fazla kesinti")] = 2,
    experiment: Annotated[
        bool, typer.Option("--experiment", help="EXPERIMENT_MODEL (API) kullan")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", help="API maliyet onayını atla")] = False,
    name: Annotated[str, typer.Option(help="Sonuç klasörü eki")] = "simulate",
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Senaryoları agent + simüle kullanıcılarla oynat (strateji × dedektör)."""
    from mucon.agent.planner_agent import PlannerAgent
    from mucon.extract.constraint_extractor import ConstraintExtractor
    from mucon.llm.client import LLMClient
    from mucon.sim.episode import Episode
    from mucon.sim.scenario_generator import ScenarioGenerator
    from mucon.sim.simulated_user import SimulatedUser
    from mucon.strategies import STRATEGIES

    cfg = load_config(app_config)
    db = _venue_db(cfg, create=False)
    scenarios = ScenarioGenerator.load(_abs(cfg.paths.scenarios_dir))[:n]
    names = [x.strip() for x in strategies.split(",") if x.strip()]
    unknown = [x for x in names if x not in STRATEGIES]
    if unknown:
        raise typer.BadParameter(f"bilinmeyen strateji: {unknown}")
    llm = LLMClient.from_config(cfg, experiment=experiment)
    if llm.provider != "ollama" and not yes:
        n_msgs = sum(len(sc.user_messages()) for sc in scenarios)
        calls = len(names) * (0 if gold else n_msgs) + len(names) * len(scenarios) * 2
        calls += len(scenarios) * 2 * ("s3_compromise" in names)  # öneri çağrıları
        typer.confirm(
            f"{llm.provider}/{llm.model} ile en fazla ~{calls} çağrı (~{calls * 900} token) "
            "yapılabilir. Devam?",
            abort=True,
        )
    g = cfg.generation
    extractor = ConstraintExtractor(
        llm, dates=planning_window(g.window_start, g.window_days), seed=cfg.seed
    )
    det = _make_detector(detector, db, llm)

    run_dir = _abs(cfg.paths.results_dir) / f"{date.today().isoformat()}_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(app_config, run_dir / "config.yaml")
    runs, transcripts = [], []
    for sc in scenarios:
        for strat_name in names:
            strat = _make_strategy(strat_name, llm, cfg, db)
            agent = PlannerAgent(llm, extractor, det, strat, db)  # type: ignore[arg-type]
            users = [SimulatedUser(p, llm, seed=cfg.seed, venue_db=db) for p in sc.personas]
            ep = Episode(
                sc, agent, users, db, gold_constraints=gold, max_interruptions=max_interruptions
            )
            res = ep.run(run_id=ep.session.id, experiment=name, seed=cfg.seed)
            runs.append(res)
            transcripts.append(
                {
                    "run_id": res.run_id,
                    "messages": [m.model_dump(mode="json") for m in ep.session.messages],
                }
            )
            flag = "ok " if res.task_success else "-- "
            typer.echo(f"{flag}{res.run_id}  turns={res.n_turns} int={res.n_interruptions}")

    (run_dir / "runs.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in runs), encoding="utf-8"
    )
    (run_dir / "transcripts.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in transcripts), encoding="utf-8"
    )
    summary = {
        "model": llm.model,
        "provider": str(llm.provider),
        "detector": detector,
        "gold_constraints": gold,
        "n_scenarios": len(scenarios),
        "n_calls": llm.n_calls,
        "usage": llm.total_usage.model_dump(),
        "strategies": summarize_runs(runs),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    typer.echo(json.dumps(summary["strategies"], indent=2))
    typer.echo(f"→ {run_dir}")


def summarize_runs(runs: list) -> dict[str, dict[str, float]]:  # type: ignore[type-arg]
    """Strateji başına özet: başarı oranı, ortalama ve en düşük memnuniyet, kesinti, tur."""
    from statistics import mean

    out: dict[str, dict[str, float]] = {}
    for strat in dict.fromkeys(r.strategy for r in runs):
        rs = [r for r in runs if r.strategy == strat]
        sats = [r.user_satisfaction for r in rs if r.user_satisfaction]
        out[strat] = {
            "n": len(rs),
            "task_success": mean(r.task_success for r in rs),
            "mean_satisfaction": mean(mean(s.values()) for s in sats) if sats else 0.0,
            "min_satisfaction": mean(min(s.values()) for s in sats) if sats else 0.0,
            "interruptions": mean(r.n_interruptions for r in rs),
            "turns": mean(r.n_turns for r in rs),
            "errors": sum(r.error is not None for r in rs),
        }
    return out


def _gold_labels(cfg: AppConfig, scenarios: list) -> list[ConflictLabel]:  # type: ignore[type-arg]
    """Altın etiketler: uzlaştırılmış insan etiketi olan senaryolarda onlar, diğerlerinde
    üretecin ortamla doğrulanmış etiketleri."""
    from mucon.eval.agreement import load_labels

    adj_path = _abs(cfg.paths.labels_dir) / "adjudicated.jsonl"
    adjudicated = load_labels(adj_path) if adj_path.exists() else []
    human = {lb.scenario_id for lb in adjudicated}
    ids = {sc.id for sc in scenarios}
    return [lb for lb in adjudicated if lb.scenario_id in ids] + [
        lb for sc in scenarios if sc.id not in human for lb in sc.gold_labels
    ]


@app.command("detect-eval")
def detect_eval(
    config: ConfigOpt = Path("configs/experiments/h5_detect.yaml"),
    extract: Annotated[
        bool,
        typer.Option(
            "--extract/--gold", help="Kısıtları çıkarıcıyla üret / senaryonun altın kısıtları"
        ),
    ] = False,
    constraints_file: Annotated[
        Path | None,
        typer.Option(
            "--constraints", help="Önceki koşunun extracted.jsonl dosyası (yeniden kullan)"
        ),
    ] = None,
    n: Annotated[int | None, typer.Option("--n", help="Senaryo sayısı (config'i ezer)")] = None,
    yes: Annotated[bool, typer.Option("--yes", help="API maliyet onayını atla")] = False,
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Çakışma dedektörlerini etiketli veride değerlendir (mesaj çifti P/R/F1)."""
    from mucon.config import load_experiment_config
    from mucon.eval.metrics import detection_report, gold_pairs, predicted_pairs
    from mucon.extract.constraint_extractor import ConstraintExtractor
    from mucon.llm.client import LLMClient
    from mucon.schemas import Constraint, Session
    from mucon.sim.scenario_generator import ScenarioGenerator

    exp = load_experiment_config(_abs(config))
    cfg = load_config(app_config)
    db = _venue_db(cfg, create=False)
    scenarios = ScenarioGenerator.load(_abs(exp.scenarios_dir))
    if exp.split is not None:
        from mucon.config import load_deberta_config
        from mucon.detect.deberta import split_scenarios

        assert exp.split_config is not None
        dc = load_deberta_config(_abs(exp.split_config))
        # bölme, split_config'in kendi senaryolarından hesaplanır (paraphrase klasörü aynı id'ler)
        keep = set(
            split_scenarios(
                ScenarioGenerator.load(_abs(dc.scenarios_dir)),
                seed=dc.seed,
                val_frac=dc.val_frac,
                test_frac=dc.test_frac,
            )[exp.split]
        )
        scenarios = [sc for sc in scenarios if sc.id in keep]
    scenarios = scenarios[: n or exp.n_scenarios]
    gold = gold_pairs(_gold_labels(cfg, scenarios))
    llm = LLMClient.from_config(cfg, experiment=exp.use_experiment_model)
    g = cfg.generation
    dates = planning_window(g.window_start, g.window_days)

    cached: dict[str, list[Constraint]] = {}
    if constraints_file is not None:
        for line in _abs(constraints_file).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            cached[row["scenario_id"]] = [Constraint.model_validate(c) for c in row["constraints"]]
        extract = True
    n_msgs = sum(len(sc.user_messages()) for sc in scenarios)
    need_extract = extract and not cached
    calls = (n_msgs if need_extract else 0) + (
        len(scenarios) if "llm_zero_shot" in exp.detectors else 0
    )
    if llm.provider != "ollama" and calls and not yes:
        typer.confirm(
            f"{llm.provider}/{llm.model} ile ~{calls} çağrı (~{calls * 1000} token) yapılacak. "
            "Devam?",
            abort=True,
        )

    mode = "extract" if extract else "gold"
    run_dir = _abs(cfg.paths.results_dir) / f"{date.today().isoformat()}_{exp.name}-{mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(_abs(config), run_dir / "experiment.yaml")
    shutil.copy(app_config, run_dir / "config.yaml")

    sessions: dict[str, Session] = {}
    extractor = ConstraintExtractor(llm, dates=dates, seed=exp.seed) if need_extract else None
    n_extract_err = 0
    for k, sc in enumerate(scenarios, start=1):
        session = Session(
            id=f"det-{sc.id}",
            scenario_id=sc.id,
            users=[p.user for p in sc.personas],
            messages=sc.user_messages(),
        )
        if not extract:
            session.constraints = list(sc.gold_constraints)
        elif cached:
            session.constraints = cached.get(sc.id, [])
        else:
            assert extractor is not None
            for m in session.messages:
                got = extractor.extract_safe(m, session)
                n_extract_err += got is None
                session.constraints.extend(got or [])
            if k % 25 == 0:
                typer.echo(f"  çıkarım {k}/{len(scenarios)}")
        sessions[sc.id] = session
    if extract:
        (run_dir / "extracted.jsonl").write_text(
            "".join(
                json.dumps(
                    {
                        "scenario_id": sid,
                        "constraints": [c.model_dump(mode="json") for c in s.constraints],
                    },
                    ensure_ascii=False,
                )
                + "\n"
                for sid, s in sessions.items()
            ),
            encoding="utf-8",
        )

    reports, rows = {}, []
    for det_name in exp.detectors:
        det = _make_detector(det_name, db, llm, exp)
        if det_name == "llm_zero_shot":
            det.seed = exp.seed  # type: ignore[attr-defined]
        pred: dict = {}  # type: ignore[type-arg]
        for k, sc in enumerate(scenarios, start=1):
            found = det.detect(sessions[sc.id])  # type: ignore[attr-defined]
            pairs = predicted_pairs(sc.id, found)
            pred.update(pairs)
            rows.append(
                {
                    "detector": det_name,
                    "scenario_id": sc.id,
                    "pairs": [
                        {"message_ids": sorted(key[1]), "type": t.value} for key, t in pairs.items()
                    ],
                }
            )
            if det_name == "llm_zero_shot" and k % 25 == 0:
                typer.echo(f"  {det_name} {k}/{len(scenarios)}")
        rep = detection_report(pred, gold, len(scenarios))
        reports[det_name] = rep.model_dump()
        if det_name == "llm_zero_shot":
            reports[det_name]["n_errors"] = det.n_errors  # type: ignore[attr-defined]
        o = rep.overall
        typer.echo(
            f"{det_name:<14} P={o.precision:.3f} R={o.recall:.3f} F1={o.f1:.3f} "
            f"tür-doğruluk={rep.type_accuracy:.3f}  {rep.recall_by_type}"
        )

    (run_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    summary = {
        "experiment": exp.name,
        "constraints": mode,
        "model": llm.model,
        "provider": str(llm.provider),
        "n_scenarios": len(scenarios),
        "split": exp.split,
        "deberta_model": exp.deberta_model if "deberta" in exp.detectors else None,
        "n_gold_conflicts": len(gold),
        "n_calls": llm.n_calls,
        "usage": llm.total_usage.model_dump(),
        "n_extraction_errors": n_extract_err,
        "detectors": reports,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    typer.echo(f"→ {run_dir}")


@app.command("deberta-train")
def deberta_train(
    config: ConfigOpt = Path("configs/experiments/h6_deberta.yaml"),
    epochs: Annotated[
        int | None, typer.Option(help="Epoch sayısı (config'i ezer; smoke test)")
    ] = None,
    name: Annotated[
        str | None, typer.Option(help="Sonuç klasörü eki (varsayılan: config adı)")
    ] = None,
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """DeBERTa çakışma sınıflandırıcısını fine-tune eder (yerel, API yok).

    → results/<tarih>_<ad>/{experiment.yaml, config.yaml, split.json, train.json, model/}
    """
    from mucon.config import load_deberta_config
    from mucon.detect.deberta import build_pair_dataset, finetune, split_scenarios
    from mucon.sim.scenario_generator import ScenarioGenerator

    dc = load_deberta_config(_abs(config))
    if epochs is not None:
        dc = dc.model_copy(update={"epochs": epochs})
    cfg = load_config(app_config)
    scenarios = ScenarioGenerator.load(_abs(dc.scenarios_dir))
    labels = _gold_labels(cfg, scenarios)
    ds = build_pair_dataset(
        scenarios,
        labels,
        seed=dc.seed,
        val_frac=dc.val_frac,
        test_frac=dc.test_frac,
        symmetric_train=dc.symmetric_train,
    )
    run_dir = _abs(cfg.paths.results_dir) / f"{date.today().isoformat()}_{name or dc.name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "experiment.yaml").write_text(
        yaml.safe_dump(dc.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    shutil.copy(app_config, run_dir / "config.yaml")
    split = split_scenarios(scenarios, seed=dc.seed, val_frac=dc.val_frac, test_frac=dc.test_frac)
    (run_dir / "split.json").write_text(json.dumps(split, indent=1) + "\n", encoding="utf-8")
    typer.echo(
        f"train={len(ds['train'])} val={len(ds['validation'])} test={len(ds['test'])} satır; "
        f"{dc.model_name}, {dc.epochs} epoch"
    )
    result = finetune(ds, dc, run_dir)
    (run_dir / "train.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    typer.echo(
        f"en iyi epoch {result['best_epoch']}: val F1={result['val_f1']:.3f} "
        f"eşik={result['threshold']:.2f}"
    )
    typer.echo(f"→ {run_dir}")


@app.command("detect-compare")
def detect_compare(
    run_dirs: Annotated[list[Path], typer.Argument(help="detect-eval sonuç klasörleri")],
    split: Annotated[
        str | None, typer.Option(help="train | validation | test (DeBERTa bölmesi)")
    ] = "test",
    split_config: Annotated[Path, typer.Option(help="Bölme seed/oranları")] = Path(
        "configs/experiments/h6_deberta.yaml"
    ),
    exclude: Annotated[
        list[str] | None, typer.Option(help="Atlanacak 'koşu:dedektör' (tekrarlanabilir)")
    ] = None,
    name: Annotated[str, typer.Option(help="Sonuç klasörü eki")] = "detect-compare",
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Koşuların dedektörlerini aynı senaryo kümesinde karşılaştırır (API çağrısı yok).

    → results/<tarih>_<ad>/{compare.json, compare.md, split_config.yaml}
    """
    from mucon.config import load_deberta_config
    from mucon.detect.deberta import split_scenarios
    from mucon.eval.compare import compare_markdown, compare_runs
    from mucon.eval.metrics import gold_pairs
    from mucon.sim.scenario_generator import ScenarioGenerator

    cfg = load_config(app_config)
    dc = load_deberta_config(_abs(split_config))
    scenarios = ScenarioGenerator.load(_abs(dc.scenarios_dir))
    if split is not None:
        keep = set(
            split_scenarios(scenarios, seed=dc.seed, val_frac=dc.val_frac, test_frac=dc.test_frac)[
                split
            ]
        )
        scenarios = [sc for sc in scenarios if sc.id in keep]
    gold = gold_pairs(_gold_labels(cfg, scenarios))
    skip = set(exclude or [])
    runs: dict[str, list[dict]] = {}  # type: ignore[type-arg]
    for d in run_dirs:
        path = _abs(d)
        rows = [
            json.loads(line)
            for line in (path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        runs[path.name] = [r for r in rows if f"{path.name}:{r['detector']}" not in skip]
    rows = compare_runs(runs, gold, scenarios)
    run_dir = _abs(cfg.paths.results_dir) / f"{date.today().isoformat()}_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(_abs(split_config), run_dir / "split_config.yaml")
    (run_dir / "compare.json").write_text(
        json.dumps(
            {"split": split, "n_scenarios": len(scenarios), "n_gold": len(gold), "rows": rows},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    md = compare_markdown(rows, len(gold))
    (run_dir / "compare.md").write_text(md, encoding="utf-8")
    typer.echo(md)
    typer.echo(f"→ {run_dir}")


@app.command()
def paraphrase(
    config: ConfigOpt = Path("configs/experiments/h6_paraphrase.yaml"),
    n: Annotated[int | None, typer.Option("--n", help="İlk n senaryo (smoke test)")] = None,
    yes: Annotated[bool, typer.Option("--yes", help="API maliyet onayını atla")] = False,
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Bir bölmenin senaryolarını anlamı koruyarak yeniden yazar (H6 genelleme testi).

    → <out_dir>/<id>.json ve results/<tarih>_<ad>/{log.jsonl, summary.json, examples.md}
    """
    from mucon.config import load_deberta_config, load_paraphrase_config
    from mucon.detect.deberta import split_scenarios
    from mucon.llm.client import LLMClient
    from mucon.sim.paraphrase import Paraphraser
    from mucon.sim.scenario_generator import ScenarioGenerator

    pc = load_paraphrase_config(_abs(config))
    dc = load_deberta_config(_abs(pc.split_config))
    cfg = load_config(app_config)
    scenarios = ScenarioGenerator.load(_abs(dc.scenarios_dir))
    keep = set(
        split_scenarios(scenarios, seed=dc.seed, val_frac=dc.val_frac, test_frac=dc.test_frac)[
            pc.split
        ]
    )
    scenarios = [sc for sc in scenarios if sc.id in keep][:n]
    llm = LLMClient.from_config(cfg, experiment=pc.use_experiment_model)
    calls = 2 * len(scenarios)
    if llm.provider != "ollama" and not yes:
        typer.confirm(
            f"{llm.provider}/{llm.model} ile ~{calls}–{calls * pc.max_attempts} çağrı yapılacak. "
            "Devam?",
            abort=True,
        )
    run_dir = _abs(cfg.paths.results_dir) / f"{date.today().isoformat()}_{pc.name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(_abs(config), run_dir / "experiment.yaml")
    shutil.copy(app_config, run_dir / "config.yaml")

    para = Paraphraser(llm, seed=pc.seed, temperature=pc.temperature, max_attempts=pc.max_attempts)
    done, logs = [], []
    for k, sc in enumerate(scenarios, start=1):
        new, log = para.paraphrase(sc)
        logs.append(log)
        if new is not None:
            done.append(new)
        if k % 10 == 0:
            typer.echo(f"  {k}/{len(scenarios)} (geçen {len(done)})")
    out_dir = _abs(pc.out_dir)
    ScenarioGenerator.save(done, out_dir)

    (run_dir / "log.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in logs), encoding="utf-8"
    )
    examples = ["| Scenario | Original | Paraphrase |", "|---|---|---|"]
    by_id = {sc.id: sc for sc in scenarios}
    for new in done:
        for old_m, new_m in zip(by_id[new.id].user_messages(), new.user_messages(), strict=True):
            shown = new_m.text if new_m.text != old_m.text else "_(kept original)_"
            examples.append(f"| {new.id} | {old_m.text} | {shown} |")
    (run_dir / "examples.md").write_text("\n".join(examples) + "\n", encoding="utf-8")
    first_try = sum(1 for r in logs if r["attempts"] and r["attempts"][0].get("ok"))  # type: ignore[index]
    summary = {
        "experiment": pc.name,
        "model": llm.model,
        "provider": str(llm.provider),
        "split": pc.split,
        "n_scenarios": len(scenarios),
        "n_paraphrased": len(done),
        "n_passed_first_attempt": first_try,
        "dropped": [r["scenario_id"] for r in logs if r["scenario_id"] not in {s.id for s in done}],
        "n_messages": sum(len(sc.user_messages()) for sc in done),
        "n_messages_reverted": sum(len(r.get("reverted", [])) for r in logs),  # type: ignore[arg-type]
        "out_dir": str(pc.out_dir),
        "n_calls": llm.n_calls,
        "usage": llm.total_usage.model_dump(),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    typer.echo(
        f"{len(done)}/{len(scenarios)} senaryo; {summary['n_messages_reverted']}/"
        f"{summary['n_messages']} mesaj orijinal kaldı (ilk denemede tam geçen {first_try}); "
        f"{llm.n_calls} çağrı → {out_dir}"
    )
    typer.echo(f"→ {run_dir}")


@app.command("dataset-stats")
def dataset_stats_cmd(
    name: Annotated[str, typer.Option(help="Sonuç klasörü eki")] = "dataset-stats",
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Veri seti istatistikleri → results/<tarih>_dataset-stats/{stats.json, stats.md}."""
    from mucon.eval.dataset_stats import dataset_stats, stats_markdown
    from mucon.sim.scenario_generator import ScenarioGenerator

    cfg = load_config(app_config)
    scenarios = ScenarioGenerator.load(_abs(cfg.paths.scenarios_dir))
    stats = dataset_stats(scenarios, _gold_labels(cfg, scenarios))
    run_dir = _abs(cfg.paths.results_dir) / f"{date.today().isoformat()}_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = stats_markdown(stats)
    (run_dir / "stats.md").write_text(md, encoding="utf-8")
    typer.echo(md)
    typer.echo(f"→ {run_dir}")


@app.command("error-analysis")
def error_analysis_cmd(
    run_dir: Annotated[Path, typer.Argument(help="detect-eval sonuç klasörü")],
    examples: Annotated[int, typer.Option(help="Türe göre gösterilecek örnek sayısı")] = 8,
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """detect-eval tahminlerinin hata analizi → <run_dir>/{errors.json, errors.md}."""
    from mucon.eval.error_analysis import analyze_errors, errors_markdown
    from mucon.eval.metrics import gold_pairs
    from mucon.sim.scenario_generator import ScenarioGenerator

    cfg = load_config(app_config)
    path = _abs(run_dir)
    rows = [
        json.loads(line)
        for line in (path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    ids = {r["scenario_id"] for r in rows}
    scenarios = [s for s in ScenarioGenerator.load(_abs(cfg.paths.scenarios_dir)) if s.id in ids]
    analysis = analyze_errors(rows, gold_pairs(_gold_labels(cfg, scenarios)), scenarios)
    (path / "errors.json").write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = errors_markdown(analysis, examples=examples)
    (path / "errors.md").write_text(md, encoding="utf-8")
    for det, a in analysis.items():
        typer.echo(f"{det:<14} FN={a['n_fn']:<4} FP={a['n_fp']:<4} {a['fp_by_scenario_kind']}")
    typer.echo(f"→ {path / 'errors.md'}")


@app.command()
def run(
    config: ConfigOpt = Path("configs/experiments/example.yaml"),
    yes: Annotated[bool, typer.Option("--yes", help="Maliyet onayını atla")] = False,
    estimate_only: Annotated[
        bool, typer.Option("--estimate-only", help="Yalnızca çağrı/maliyet tahminini yazdır")
    ] = False,
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Strateji × dedektör × senaryo deneyini koş."""
    from mucon import runner
    from mucon.config import load_experiment_config
    from mucon.llm.client import LLMClient

    exp = load_experiment_config(_abs(config))
    cfg = load_config(app_config)
    _venue_db(cfg, create=False)
    try:
        scenarios = runner.load_scenarios(exp)
        est = runner.estimate_cost(exp, scenarios)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    llm = LLMClient.from_config(cfg, experiment=exp.use_experiment_model)
    typer.echo(
        f"{exp.name}: {len(scenarios)} senaryo × {len(runner.strategy_labels(exp))} strateji × "
        f"{len(exp.detectors)} dedektör = {est['n_runs']} koşu  [{llm.provider}/{llm.model}]"
    )
    typer.echo(
        f"LLM çağrısı: beklenen ~{est['n_calls_expected']}, en fazla {est['n_calls_max']}; "
        f"token: ~{est['prompt_tokens_expected']} girdi + ~{est['completion_tokens_expected']} "
        f"çıktı; maliyet: ~${runner.estimated_usd(exp, est):.2f} "
        f"(üst sınır ${runner.estimated_usd(exp, est, upper=True):.2f})"
    )
    if estimate_only:
        return
    if llm.provider != "ollama" and est["n_calls_max"] and not yes:
        typer.confirm("API ile koşulacak. Devam?", abort=True)

    def show(res: object) -> None:
        flag = "ok " if res.task_success else "-- "  # type: ignore[attr-defined]
        err = f"  ERROR {res.error}" if res.error else ""  # type: ignore[attr-defined]
        typer.echo(
            f"{flag}{res.run_id}  turns={res.n_turns} int={res.n_interruptions}{err}"  # type: ignore[attr-defined]
        )

    runs = runner.run_experiment(exp, cfg, on_result=show)
    for row in runner.summarize(runs, exp):
        typer.echo(
            f"{row['strategy']:<14} {row['detector']:<14} n={row['n']:<4} "
            f"success={row['task_success']:.3f} sat={row['mean_satisfaction']:.3f} "
            f"min={row['min_satisfaction']:.3f} gap={row['satisfaction_gap']:.3f} "
            f"int={row['interruptions']:.2f} turns={row['turns']:.2f} "
            f"${row['cost_usd']:.3f} err={row['errors']}"
        )
    run_dir = _abs(cfg.paths.results_dir) / f"{date.today().isoformat()}_{exp.name}"
    typer.echo(f"→ {run_dir}")


@app.command()
def analyze(
    results_dir: Annotated[Path, typer.Argument(help="results/<tarih>_<deney>/ klasörü")],
    correction: Annotated[
        str, typer.Option(help="Çoklu karşılaştırma düzeltmesi: holm | bonferroni | none")
    ] = "holm",
    figures: Annotated[bool, typer.Option("--figures/--no-figures", help="Grafik üret")] = True,
    app_config: AppConfigOpt = DEFAULT_CONFIG_PATH,
) -> None:
    """Sonuçları özetle: metrics.csv, wilcoxon.csv, tür ve grup büyüklüğü kırılımları, grafikler."""
    from mucon import runner

    path = _abs(results_dir)
    runs = runner.load_runs(path / "runs.jsonl")
    if not runs:
        raise typer.BadParameter(f"{path / 'runs.jsonl'} yok ya da boş")
    if correction not in ("holm", "bonferroni", "none"):
        raise typer.BadParameter(f"bilinmeyen düzeltme: {correction}")
    saved = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8")) or {}
    exp = ExperimentConfig.model_validate(saved["experiment"])
    cfg = load_config(app_config)
    db = _venue_db(cfg, create=False)
    scenarios = runner.load_scenarios(exp)
    runs = runner.sort_runs(runs, exp, scenarios)
    metrics, tests = runner.analyze_runs(
        runs,
        exp,
        correction=correction,  # type: ignore[arg-type]
        scenarios=scenarios,
        venue_db=db,
    )
    df = runner.runs_frame(runs, scenarios, db)
    metrics.to_csv(path / "metrics.csv", index=False)
    tests.to_csv(path / "wilcoxon.csv", index=False)
    df.to_csv(path / "runs.csv", index=False)
    runner.breakdown(df, "kind").to_csv(path / "by_kind.csv", index=False)
    runner.breakdown(df, "n_users").to_csv(path / "by_group_size.csv", index=False)
    typer.echo(metrics.round(3).to_string(index=False))
    if not tests.empty:
        sig = tests[tests["p_adjusted"] < 0.05]
        typer.echo(f"\nAnlamlı farklar (p_adjusted < 0.05): {len(sig)} / {len(tests)}")
        if not sig.empty:
            typer.echo(sig.round(4).to_string(index=False))
    if figures:
        from mucon.eval.plots import experiment_figures

        for fig in experiment_figures(df, path / "figures"):
            typer.echo(f"→ {fig}")
    typer.echo(f"→ {path} (metrics.csv, wilcoxon.csv, runs.csv, by_kind.csv, by_group_size.csv)")


if __name__ == "__main__":
    app()
