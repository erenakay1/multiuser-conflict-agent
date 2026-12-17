"""Çakışma dedektörü arayüzü."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from mucon.schemas import Conflict, Session


class ConflictDetector(ABC):
    """Bir oturumdaki kullanıcı talimatları arasındaki çakışmaları tespit eder."""

    name: ClassVar[str]
    # True → dedektör mesaj çiftleri üzerinde çalışır (zero-shot LLM, DeBERTa): hangi kısıtların
    # çakıştığını bilmez, çakışmayı mesajların tüm kısıtlarına eşler. Agent bu eşlemeyi daraltır.
    message_level: ClassVar[bool] = False

    @abstractmethod
    def detect(self, session: Session) -> list[Conflict]:
        """Oturumdaki tüm çakışmaları döndürür (çakışma yoksa boş liste)."""
