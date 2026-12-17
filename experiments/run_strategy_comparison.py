"""RQ2 — Stratejilerin görev başarısı, adalet ve verimlilik açısından karşılaştırılması.

`mucon run` + `mucon analyze` komutlarının tek adımlı sarmalayıcısı.

Kullanım:
    LLM_PROVIDER=deepinfra uv run python experiments/run_strategy_comparison.py \
        configs/experiments/h8_strategies.yaml
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

from mucon.__main__ import analyze, run
from mucon.config import DEFAULT_CONFIG_PATH, load_config, load_experiment_config


def main(config_path: Path) -> None:
    """Deneyi koşar (API ise onay ister), sonra metrik tablolarını, Wilcoxon testlerini ve
    grafikleri üretir."""
    run(config=config_path, yes=False, estimate_only=False, app_config=DEFAULT_CONFIG_PATH)
    exp = load_experiment_config(config_path)
    results = load_config().paths.results_dir / f"{date.today().isoformat()}_{exp.name}"
    analyze(results_dir=results, correction="holm", figures=True, app_config=DEFAULT_CONFIG_PATH)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("configs/experiments/example.yaml"))
