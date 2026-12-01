"""Agent'ın çağırabildiği ortam araçları (mock mekan DB üzerinde).

Araçlar hem deterministik planlayıcı (`planner_agent.py`) hem de ileride LLM araç çağrısı için
kullanılır; `tool_specs()` aynı araçların OpenAI `tools` biçimindeki şemalarıdır.
"""

from __future__ import annotations

from typing import Any

from mucon.env.event_planning import ACTIVITIES, DIETS, LOCATIONS, VenueDB
from mucon.schemas import Venue


def search_venues(
    db: VenueDB,
    *,
    date: str | None = None,
    max_price: float | None = None,
    location: str | None = None,
    diet: list[str] | None = None,
    min_capacity: int | None = None,
    accessible: bool | None = None,
    activity: str | None = None,
) -> list[Venue]:
    """Filtrelere uyan mekanları arar (`activity`: mekan etiketi, ör. 'bowling')."""
    found = db.search(
        date=date,
        max_price=max_price,
        location=location,
        diet=diet,
        min_capacity=min_capacity,
        accessible=accessible,
    )
    if activity is not None:
        found = [v for v in found if activity in v.tags]
    return found


def check_price(db: VenueDB, venue_id: str, n_people: int) -> float:
    """Grubun toplam fiyatı (kişi başı fiyat × kişi sayısı). Bilinmeyen mekan: KeyError."""
    if n_people <= 0:
        raise ValueError("n_people pozitif olmalı")
    return db.get(venue_id).price_per_person * n_people


def check_availability(db: VenueDB, venue_id: str, date: str) -> bool:
    """Mekan verilen tarihte müsait mi? Bilinmeyen mekan: KeyError."""
    return date in db.get(venue_id).available_dates


def _fn(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def tool_specs() -> list[dict[str, Any]]:
    """Araçların LLM'e verilecek JSON şema tanımları (OpenAI tools formatı)."""
    date = {"type": "string", "description": "ISO date YYYY-MM-DD"}
    venue_id = {"type": "string", "description": "Venue id, e.g. v001"}
    return [
        _fn(
            "search_venues",
            "Search the venue database. All filters are optional and combined with AND.",
            {
                "date": date,
                "max_price": {"type": "number", "description": "Max price per person (TL)"},
                "location": {"type": "string", "enum": list(LOCATIONS)},
                "diet": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(DIETS)},
                    "description": "Diet options the venue must ALL offer",
                },
                "min_capacity": {"type": "integer", "minimum": 1},
                "accessible": {"type": "boolean", "description": "Wheelchair accessible"},
                "activity": {"type": "string", "enum": list(ACTIVITIES)},
            },
            [],
        ),
        _fn(
            "check_price",
            "Total price for the group at a venue (price per person x number of people).",
            {"venue_id": venue_id, "n_people": {"type": "integer", "minimum": 1}},
            ["venue_id", "n_people"],
        ),
        _fn(
            "check_availability",
            "Whether a venue is available on a date.",
            {"venue_id": venue_id, "date": date},
            ["venue_id", "date"],
        ),
    ]


def call_tool(db: VenueDB, name: str, arguments: dict[str, Any]) -> Any:
    """Ada göre aracı çağırır (LLM araç çağrılarını yürütmek için). Bilinmeyen ad: KeyError."""
    tools = {
        "search_venues": search_venues,
        "check_price": check_price,
        "check_availability": check_availability,
    }
    return tools[name](db, **arguments)
