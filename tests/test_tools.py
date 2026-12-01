import pytest

from mucon.agent.tools import (
    call_tool,
    check_availability,
    check_price,
    search_venues,
    tool_specs,
)
from mucon.env.event_planning import VenueDB
from mucon.schemas import Venue


@pytest.fixture
def db() -> VenueDB:
    return VenueDB(
        [
            Venue(
                id="v001",
                name="Bowling 1",
                location="Kadıköy",
                capacity=30,
                price_per_person=400.0,
                diet_options=["vegan"],
                available_dates=["2026-12-04"],
                accessible=True,
                tags=["bowling"],
            ),
            Venue(
                id="v002",
                name="Cafe 2",
                location="Şişli",
                capacity=20,
                price_per_person=200.0,
                available_dates=["2026-12-05"],
                tags=["cafe"],
            ),
        ]
    )


def test_search_filters(db: VenueDB) -> None:
    assert [v.id for v in search_venues(db)] == ["v001", "v002"]
    assert [v.id for v in search_venues(db, activity="cafe")] == ["v002"]
    assert [v.id for v in search_venues(db, max_price=300)] == ["v002"]
    assert [v.id for v in search_venues(db, accessible=True, diet=["vegan"])] == ["v001"]
    assert search_venues(db, date="2026-12-04", location="Şişli") == []


def test_price_and_availability(db: VenueDB) -> None:
    assert check_price(db, "v002", 4) == 800.0
    with pytest.raises(ValueError):
        check_price(db, "v002", 0)
    assert check_availability(db, "v001", "2026-12-04")
    assert not check_availability(db, "v001", "2026-12-05")
    with pytest.raises(KeyError):
        check_availability(db, "nope", "2026-12-04")


def test_tool_specs_match_functions(db: VenueDB) -> None:
    names = [s["function"]["name"] for s in tool_specs()]
    assert names == ["search_venues", "check_price", "check_availability"]
    assert call_tool(db, "check_price", {"venue_id": "v001", "n_people": 2}) == 800.0
    assert [v.id for v in call_tool(db, "search_venues", {"activity": "bowling"})] == ["v001"]
