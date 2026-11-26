"""Tests for events.py: every kind of messy input we found in the feed, and what we turn it into.

NOTE TO SELF: `upsert()` builds a clean, valid message. Each test changes one thing about it to check one quirk.
"""

import json
from collections import Counter
from datetime import UTC, datetime

import pytest

from recommender.config import PROJECT_ROOT
from recommender.events import (
    CompanyStruckOff,
    CompanyUpserted,
    InvalidEvent,
    normalise_state,
    parse_event,
    parse_timestamp,
)

FEED = PROJECT_ROOT / "data" / "feed.jsonl"


def upsert(**overrides: object) -> str:
    message = {
        "type": "company-upserted",
        "registrationNumber": "SYN-001550",
        "updatedAt": "2026-08-14T09:00:00+08:00",
        "data": {
            "companyName": "Sinar Teguh Bakery Sdn. Bhd.",
            "natureOfBusiness": "Operating cafes and coffee shops in the Klang Valley",
            "state": "Selangor",
            "industry": "Food & Beverage",
        },
    }
    message.update(overrides)
    return json.dumps(message)


def test_parses_a_clean_upsert() -> None:
    assert parse_event(upsert()) == CompanyUpserted(
        registration_number="SYN-001550",
        updated_at=datetime(2026, 8, 14, 1, 0, tzinfo=UTC),
        company_name="Sinar Teguh Bakery Sdn. Bhd.",
        nature_of_business="Operating cafes and coffee shops in the Klang Valley",
        state="Selangor",
        industry="Food & Beverage",
    )


def test_parses_a_strike_off() -> None:
    body = json.dumps({"type": "company-struck-off", "registrationNumber": "SYN-000561", "updatedAt": 1786671038000})
    assert parse_event(body) == CompanyStruckOff("SYN-000561", datetime(2026, 8, 14, 1, 30, 38, tzinfo=UTC))


@pytest.mark.parametrize("raw", [" SYN-001550 ", "syn-001550", "Syn-001550"])
def test_normalises_registration_numbers(raw: str) -> None:
    assert parse_event(upsert(registrationNumber=raw)).registration_number == "SYN-001550"


@pytest.mark.parametrize(
    "raw",
    [
        "2026-08-14T09:00:00+08:00",  # with offset
        "2026-08-14T01:00:00Z",  # UTC
        "2026-08-14T09:00:00",  # no offset: Malaysia time
        1786669200000,  # epoch milliseconds
        1786669200,  # epoch seconds
    ],
)
def test_every_timestamp_shape_means_the_same_instant(raw: object) -> None:
    assert parse_timestamp(raw) == datetime(2026, 8, 14, 1, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("SELANGOR", "Selangor"), ("kuala lumpur", "Kuala Lumpur"), ("  Pulau  Pinang ", "Pulau Pinang"), (None, None)],
)
def test_normalises_states(raw: str | None, expected: str | None) -> None:
    assert normalise_state(raw) == expected


def test_keeps_an_unknown_state_rather_than_dropping_it() -> None:
    assert normalise_state("Singapore") == "Singapore"


def test_missing_optional_fields_become_none() -> None:
    event = parse_event(upsert(data={"companyName": "X Sdn. Bhd.", "natureOfBusiness": None, "state": " "}))
    assert isinstance(event, CompanyUpserted)
    assert (event.nature_of_business, event.state, event.industry) == (None, None, None)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ('{"type": "company-upserted", "registrationNumber": "SYN-0', "invalid_json"),
        ("null", "not_an_object"),
        (upsert(registrationNumber=None), "invalid_registration_number"),
        (upsert(registrationNumber=119), "invalid_registration_number"),
        (upsert(registrationNumber="ABC-1"), "invalid_registration_number"),
        (upsert(updatedAt=None), "missing_updated_at"),
        (upsert(updatedAt="yesterday"), "invalid_updated_at"),
        (upsert(updatedAt=True), "invalid_updated_at"),
        (upsert(data="companyName=Foo; state=Perak"), "invalid_data"),
        (upsert(data=None), "invalid_data"),
        (upsert(data={"natureOfBusiness": "Trading"}), "missing_company_name"),
        (upsert(type="company-renamed"), "unknown_type"),
    ],
)
def test_rejects_unusable_messages_with_a_reason(body: str, reason: str) -> None:
    with pytest.raises(InvalidEvent) as error:
        parse_event(body)
    assert error.value.reason == reason


def test_the_real_feed_yields_every_company() -> None:
    """The README says 2,000 companies. Each one must survive parsing, or it would be missing from the portal."""
    companies: set[str] = set()
    rejected: Counter[str] = Counter()
    for line in FEED.read_text(encoding="utf-8").splitlines():
        try:
            companies.add(parse_event(line).registration_number)
        except InvalidEvent as error:
            rejected[error.reason] += 1
    assert len(companies) == 2000
    assert sum(rejected.values()) == 37
