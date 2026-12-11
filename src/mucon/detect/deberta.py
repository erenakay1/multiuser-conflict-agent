"""Fine-tune edilmiş DeBERTa/NLI dedektörü.

`transformers`/`torch` opsiyoneldir (`uv sync --extra ml`); bu yüzden import'lar
fonksiyon içinde yapılmalı, modül seviyesinde değil.
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from mucon.detect.base import ConflictDetector
from mucon.eval.dataset_stats import scenario_kind
from mucon.schemas import Conflict, ConflictLabel, Message, Scenario, Session

if TYPE_CHECKING:
    from datasets import DatasetDict


class DebertaNLIDetector(ConflictDetector):
    """Mesaj çiftlerini NLI ile sınıflar; 'contradiction' olasılığı eşiği aşarsa çakışma."""

    name: ClassVar[str] = "deberta"

    def __init__(
        self,
        model_path: str | Path = "microsoft/deberta-v3-base",
        *,
        threshold: float = 0.5,
        device: str | None = None,
    ) -> None:
        self.model_path = model_path
        self.threshold = threshold
        self.device = device

    def load(self) -> None:
        """Model ve tokenizer'ı yükler (lazy import)."""
        # TODO(H6): transformers AutoModelForSequenceClassification yükleme
        raise NotImplementedError

    def detect(self, session: Session) -> list[Conflict]:
        # TODO(H6): mesaj çiftleri üzerinde NLI çıkarımı
        raise NotImplementedError


SPLITS: tuple[str, ...] = ("train", "validation", "test")


def message_text(message: Message) -> str:
    """Modele giden mesaj metni; konuşmacı öne eklenir (revision çakışmaları aynı kullanıcıdan)."""
    return f"{message.user_id}: {message.text}"


def split_scenarios(
    scenarios: list[Scenario], *, seed: int, val_frac: float, test_frac: float
) -> dict[str, list[str]]:
    """Senaryo kimliklerini train/validation/test'e böler; senaryo türüne göre tabakalı.

    Her türde önce test, sonra validation payı ayrılır (yuvarlanarak); kalan train'e gider.
    """
    rng = random.Random(seed)
    by_kind: dict[str, list[str]] = defaultdict(list)
    for sc in sorted(scenarios, key=lambda s: s.id):
        by_kind[scenario_kind(sc)].append(sc.id)
    out: dict[str, list[str]] = {name: [] for name in SPLITS}
    for kind in sorted(by_kind):
        ids = by_kind[kind]
        rng.shuffle(ids)
        n_test = round(len(ids) * test_frac)
        n_val = round(len(ids) * val_frac)
        out["test"] += ids[:n_test]
        out["validation"] += ids[n_test : n_test + n_val]
        out["train"] += ids[n_test + n_val :]
    return {name: sorted(ids) for name, ids in out.items()}


def pair_rows(
    scenarios: list[Scenario], labels: list[ConflictLabel], *, symmetric: bool = False
) -> list[dict[str, object]]:
    """Etiketli mesaj çiftlerinden model satırları: premise, hypothesis, label (1 = çakışma).

    Premise her zaman konuşmada önce gelen mesajdır; `symmetric` ise ters sırası da eklenir.
    """
    by_scenario: dict[str, dict[str, Message]] = {
        sc.id: {m.id: m for m in sc.user_messages()} for sc in scenarios
    }
    rows: list[dict[str, object]] = []
    for lb in sorted(labels, key=lambda x: (x.scenario_id, sorted(x.message_ids))):
        msgs = by_scenario.get(lb.scenario_id)
        if msgs is None:
            continue
        pair = sorted((msgs[mid] for mid in lb.message_ids), key=lambda m: m.turn)
        if len(pair) != 2:
            raise ValueError(f"{lb.scenario_id}: yalnızca ikili etiketler destekleniyor")
        first, second = pair
        orders = [(first, second), (second, first)] if symmetric else [(first, second)]
        for a, b in orders:
            rows.append(
                {
                    "scenario_id": lb.scenario_id,
                    "message_ids": [a.id, b.id],
                    "premise": message_text(a),
                    "hypothesis": message_text(b),
                    "label": int(lb.has_conflict),
                    "conflict_type": lb.conflict_type.value if lb.conflict_type else "none",
                }
            )
    return rows


def build_pair_dataset(
    scenarios: list[Scenario],
    labels: list[ConflictLabel],
    *,
    seed: int,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    symmetric_train: bool = True,
) -> DatasetDict:
    """Etiketlerden train/validation/test çift veri seti kurar (`datasets.DatasetDict`).

    Bölme senaryo bazındadır; `symmetric_train` yalnızca train'i iki yönlü çoğaltır.
    """
    from datasets import Dataset, DatasetDict

    split = split_scenarios(scenarios, seed=seed, val_frac=val_frac, test_frac=test_frac)
    by_id = {sc.id: sc for sc in scenarios}
    return DatasetDict(
        {
            name: Dataset.from_list(
                pair_rows(
                    [by_id[i] for i in ids],
                    labels,
                    symmetric=symmetric_train and name == "train",
                )
            )
            for name, ids in split.items()
        }
    )


def finetune(train: object, eval: object, out_dir: Path, *, seed: int, epochs: int = 3) -> Path:
    """DeBERTa'yı çakışma çiftleri üzerinde fine-tune eder; checkpoint yolunu döndürür."""
    # TODO(H6): DeBERTa fine-tune (transformers Trainer)
    raise NotImplementedError
