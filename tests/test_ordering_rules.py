"""Tests for the "latest wins" and "struck-off stays hidden" rules in store.py.

NOTE TO SELF: these rules are plain functions, so they can be tested here without a database.
T9, T10 and T11 are 9am, 10am and 11am on the same day.
"""

from datetime import UTC, datetime

from recommender.events import CompanyStruckOff, CompanyUpserted
from recommender.store import StoredCompany, is_newer, should_strike_off, struck_off_after_update

T9 = datetime(2026, 8, 14, 9, tzinfo=UTC)
T10 = datetime(2026, 8, 14, 10, tzinfo=UTC)
T11 = datetime(2026, 8, 14, 11, tzinfo=UTC)


def update_at(time: datetime) -> CompanyUpserted:
    """An upsert message for the same test company, sent at `time`."""
    return CompanyUpserted("SYN-000001", time, "A Sdn. Bhd.", "Trading", "Perak", "Retail")


def strike_off_at(time: datetime) -> CompanyStruckOff:
    return CompanyStruckOff("SYN-000001", time)


def stored(details_from: datetime | None, message_id: str = "m", struck_off: datetime | None = None) -> StoredCompany:
    """What's already in the database for the test company."""
    return StoredCompany(details_from, message_id, struck_off, embedding_key=None)


# --- Rule 1: latest wins ---


def test_first_update_is_always_saved() -> None:
    assert is_newer(None, update_at(T9), "m")


def test_newer_update_replaces_older() -> None:
    assert is_newer(stored(T9), update_at(T10), "m2")


def test_late_older_update_is_ignored() -> None:
    assert not is_newer(stored(T10), update_at(T9), "m2")


def test_same_message_twice_is_ignored() -> None:
    assert not is_newer(stored(T10, "m1"), update_at(T10), "m1")


def test_same_time_tie_is_decided_by_message_id_in_either_order() -> None:
    assert is_newer(stored(T10, "aaa"), update_at(T10), "bbb")
    assert not is_newer(stored(T10, "bbb"), update_at(T10), "aaa")


# --- Rule 2: struck-off stays hidden ---


def test_older_update_keeps_a_struck_off_company_hidden() -> None:
    assert struck_off_after_update(stored(T9, struck_off=T10), update_at(T9)) == T10


def test_newer_update_brings_a_struck_off_company_back() -> None:
    assert struck_off_after_update(stored(T9, struck_off=T10), update_at(T11)) is None


def test_strike_off_for_an_unknown_company_is_recorded() -> None:
    assert should_strike_off(None, strike_off_at(T10))


def test_strike_off_after_an_older_update_applies() -> None:
    assert should_strike_off(stored(T9), strike_off_at(T10))


def test_strike_off_older_than_the_latest_update_is_ignored() -> None:
    assert not should_strike_off(stored(T11), strike_off_at(T10))


def test_second_strike_off_changes_nothing() -> None:
    assert not should_strike_off(stored(T9, struck_off=T10), strike_off_at(T10))
