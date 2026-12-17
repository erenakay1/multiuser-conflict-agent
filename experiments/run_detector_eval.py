"""RQ1 — Çakışma dedektörlerinin etiketli veride P/R/F1 değerlendirmesi.

`mucon detect-eval` komutunun sarmalayıcısı (ayrıntılı seçenekler için: `mucon detect-eval --help`).

Kullanım: uv run python experiments/run_detector_eval.py configs/experiments/h5_detect.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

from mucon.__main__ import app


def main(config_path: Path) -> None:
    """Etiketli senaryoları yükler, her dedektörü koşar, P/R/F1'i results/ altına yazar."""
    app(["detect-eval", "--config", str(config_path)])


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("configs/experiments/example.yaml"))
