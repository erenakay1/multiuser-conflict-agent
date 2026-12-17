"""Fine-tune edilmiş DeBERTa/NLI dedektörü.

`transformers`/`torch` opsiyoneldir (`uv sync --extra ml`); bu yüzden import'lar
fonksiyon içinde yapılmalı, modül seviyesinde değil.
"""

from __future__ import annotations

import itertools
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from mucon.detect.base import ConflictDetector
from mucon.eval.dataset_stats import scenario_kind
from mucon.schemas import (
    Conflict,
    ConflictLabel,
    ConflictType,
    Message,
    MessageRole,
    Scenario,
    Session,
)

THRESHOLD_FILE = "threshold.json"

if TYPE_CHECKING:
    from datasets import DatasetDict

    from mucon.config import DebertaConfig


def _saved_threshold(model_path: str | Path, default: float = 0.5) -> float:
    """Fine-tune checkpoint'indeki threshold.json (validation'da seçilen eşik), yoksa default."""
    path = Path(model_path) / THRESHOLD_FILE
    if path.is_file():
        return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])
    return default


class DebertaNLIDetector(ConflictDetector):
    """Mesaj çiftlerini NLI ile sınıflar; çakışma olasılığı eşiği aşarsa çakışma.

    `threshold` verilmezse checkpoint'teki threshold.json, o da yoksa 0.5 kullanılır.
    """

    name: ClassVar[str] = "deberta"
    message_level: ClassVar[bool] = True

    def __init__(
        self,
        model_path: str | Path = "microsoft/deberta-v3-base",
        *,
        threshold: float | None = None,
        device: str | None = None,
        symmetric: bool = True,
        max_length: int = 128,
        batch_size: int = 32,
    ) -> None:
        self.model_path = model_path
        self.threshold = threshold if threshold is not None else _saved_threshold(model_path)
        self.device = device
        self.symmetric = symmetric
        self.max_length = max_length
        self.batch_size = batch_size
        self._model: Any = None
        self._tokenizer: Any = None
        self._conflict_index = 1

    def load(self) -> None:
        """Model ve tokenizer'ı yükler (lazy import).

        3 sınıflı MNLI modelinde 'contradiction' sınıfı, fine-tune edilmiş ikili modelde
        1 numaralı sınıf (çakışma) kullanılır.
        """
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self.device is None:
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
        self._model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_path), dtype=torch.float32
        )
        self._model.to(self.device).eval()
        id2label = {int(k): str(v).lower() for k, v in self._model.config.id2label.items()}
        contra = [i for i, name in id2label.items() if name.startswith("contradict")]
        self._conflict_index = contra[0] if contra else 1

    def pair_scores(self, pairs: list[tuple[str, str]]) -> list[float]:
        """(premise, hypothesis) çiftleri için çakışma olasılıkları."""
        import torch

        if not pairs:
            return []
        if self._model is None:
            self.load()
        out: list[float] = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i : i + self.batch_size]
            enc = self._tokenizer(
                [p for p, _ in batch],
                [h for _, h in batch],
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                probs = self._model(**enc).logits.float().softmax(dim=-1)
            out.extend(probs[:, self._conflict_index].tolist())
        return out

    def detect(self, session: Session) -> list[Conflict]:
        """Tüm kullanıcı mesajı çiftlerini skorlar; eşiği aşanlar çakışma.

        `symmetric` ise iki yönün ortalaması alınır. NLI tür vermez: aynı kullanıcı →
        revision, farklı kullanıcılar → direct (tür doğruluğu bu dedektör için anlamlı değil).
        """
        msgs = sorted(
            (m for m in session.messages if m.role == MessageRole.USER), key=lambda m: m.turn
        )
        combos = list(itertools.combinations(msgs, 2))
        if not combos:
            return []
        inputs = [(message_text(a), message_text(b)) for a, b in combos]
        if self.symmetric:
            inputs += [(h, p) for p, h in inputs]
        scores = self.pair_scores(inputs)
        if self.symmetric:
            n = len(combos)
            scores = [(scores[k] + scores[n + k]) / 2 for k in range(n)]

        by_msg: dict[str, list[str]] = defaultdict(list)
        for c in session.constraints:
            by_msg[c.source_message_id or ""].append(c.id)
        out: list[Conflict] = []
        for (a, b), score in zip(combos, scores, strict=True):
            if score < self.threshold:
                continue
            cons = by_msg.get(a.id, []) + by_msg.get(b.id, [])
            out.append(
                Conflict(
                    id=f"{self.name}-{len(out) + 1}",
                    constraint_ids=cons if len(cons) >= 2 else [],
                    user_ids=sorted({a.user_id or "", b.user_id or ""}),
                    type=ConflictType.REVISION if a.user_id == b.user_id else ConflictType.DIRECT,
                    detector=self.name,
                    confidence=round(score, 4),
                    message_ids=[a.id, b.id],
                )
            )
        return out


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


def best_threshold(labels: list[int], scores: list[float]) -> tuple[float, float]:
    """F1'i en yüksek yapan eşik (0.01–0.99 ızgarası) ve o F1; eşitlikte küçük eşik."""
    n_gold = sum(labels)
    best = (0.5, 0.0)
    for k in range(1, 100):
        t = k / 100
        pred = [s >= t for s in scores]
        tp = sum(p and y == 1 for p, y in zip(pred, labels, strict=True))
        n_pred = sum(pred)
        if not tp:
            continue
        prec, rec = tp / n_pred, tp / n_gold
        f1 = 2 * prec * rec / (prec + rec)
        if f1 > best[1] + 1e-12:
            best = (t, f1)
    return best


def finetune(ds: DatasetDict, cfg: DebertaConfig, out_dir: Path) -> dict[str, object]:
    """İkili çakışma sınıflandırıcısını fine-tune eder (sade torch döngüsü, MPS/CPU).

    - Başlangıç `cfg.model_name`; sınıflandırma katmanı 2 sınıfla yeniden kurulur.
    - Sınıf dengesizliği için ters frekans ağırlıklı çapraz entropi.
    - Her epoch sonunda validation'da en iyi eşik ve F1 ölçülür; en iyi epoch
      `out_dir/model/` altına, eşiği `threshold.json`'a kaydedilir.
    Döndürür: epoch geçmişi ve seçilen epoch/eşik.
    """
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    torch.manual_seed(cfg.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=2,
        id2label={0: "no_conflict", 1: "conflict"},
        label2id={"no_conflict": 0, "conflict": 1},
        ignore_mismatched_sizes=True,
        dtype=torch.float32,  # checkpoint fp16; MPS'te fp16 eğitim NaN veriyor
    ).to(device)

    train = ds["train"]
    labels = torch.tensor(train["label"])
    n_pos = int(labels.sum())
    weight = torch.tensor([1.0, (len(labels) - n_pos) / max(n_pos, 1)], device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)

    steps_per_epoch = -(-len(train) // cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    gen = torch.Generator().manual_seed(cfg.seed)

    def encode(rows: dict[str, list[object]]) -> Any:
        return tok(
            rows["premise"],
            rows["hypothesis"],
            truncation=True,
            max_length=cfg.max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)

    def val_scores() -> list[float]:
        model.eval()
        val = ds["validation"]
        out: list[float] = []
        with torch.no_grad():
            for i in range(0, len(val), 64):
                rows = val[i : i + 64]
                fwd = encode(rows)
                rev = encode({"premise": rows["hypothesis"], "hypothesis": rows["premise"]})
                p1 = model(**fwd).logits.float().softmax(-1)[:, 1]
                p2 = model(**rev).logits.float().softmax(-1)[:, 1]
                out.extend(((p1 + p2) / 2).tolist())
        return out

    history: list[dict[str, float]] = []
    best_f1, best_epoch, best_t = -1.0, 0, 0.5
    model_dir = out_dir / "model"
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = torch.randperm(len(train), generator=gen).tolist()
        running = 0.0
        for step in range(steps_per_epoch):
            idx = order[step * cfg.batch_size : (step + 1) * cfg.batch_size]
            batch = train[idx]
            logits = model(**encode(batch)).logits.float()
            loss = loss_fn(logits, torch.tensor(batch["label"], device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running += loss.item()
            if (step + 1) % 50 == 0:
                print(
                    f"  epoch {epoch} adım {step + 1}/{steps_per_epoch} "
                    f"loss={running / (step + 1):.4f}"
                )
        t, f1 = best_threshold(ds["validation"]["label"], val_scores())
        history.append(
            {
                "epoch": epoch,
                "train_loss": running / steps_per_epoch,
                "val_f1": f1,
                "val_threshold": t,
            }
        )
        print(
            f"epoch {epoch}: train_loss={running / steps_per_epoch:.4f} val_F1={f1:.3f} (t={t:.2f})"
        )
        if f1 > best_f1:
            best_f1, best_epoch, best_t = f1, epoch, t
            model.save_pretrained(model_dir)
            tok.save_pretrained(model_dir)
            (model_dir / THRESHOLD_FILE).write_text(
                json.dumps({"threshold": t, "val_f1": f1, "epoch": epoch}) + "\n", encoding="utf-8"
            )
    return {
        "device": device,
        "n_train_rows": len(train),
        "n_train_pos": n_pos,
        "history": history,
        "best_epoch": best_epoch,
        "val_f1": best_f1,
        "threshold": best_t,
        "model_dir": str(model_dir),
    }
