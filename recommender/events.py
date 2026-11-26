"""Turns raw queue messages into clean, predictable Python objects.

NOTE TO SELF: the feed is messy (see DESIGN.md). All the cleaning happens here, so every other file can trust what it
gets. If a message can't be cleaned, we raise InvalidEvent with a short reason, and the consumer saves it to the
rejected_events table.

The two kinds of messages we keep:
    CompanyUpserted  - "this company exists, here are its details"
    CompanyStruckOff - "this company has been deregistered"
"""

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone

# Timestamps sent without an offset are assumed to be Malaysia time (UTC+8), like every other message in the feed.
MALAYSIA_TIME = timezone(timedelta(hours=8))

# A valid registration number looks like "SYN-001550".
REGISTRATION_NUMBER = re.compile(r"^SYN-\d{6}$")

# The official spelling of each state. We match the feed's values against these, ignoring case.
STATES = [
    "Johor", "Kedah", "Kelantan", "Melaka", "Negeri Sembilan", "Pahang", "Perak", "Perlis", "Pulau Pinang",
    "Sabah", "Sarawak", "Selangor", "Terengganu", "Kuala Lumpur", "Labuan", "Putrajaya",
]  # fmt: skip
STATE_BY_LOWERCASE = {state.lower(): state for state in STATES}  # "kuala lumpur" -> "Kuala Lumpur"


class InvalidEvent(ValueError):
    """Raised when a message can't be used. `reason` is a short code, e.g. "invalid_json"."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class CompanyUpserted:
    registration_number: str
    updated_at: datetime  # always in UTC
    company_name: str
    nature_of_business: str | None  # None means the feed didn't give one
    state: str | None
    industry: str | None


@dataclass(frozen=True)
class CompanyStruckOff:
    registration_number: str
    updated_at: datetime  # always in UTC


def parse_event(body: bytes | str) -> CompanyUpserted | CompanyStruckOff:
    """Read one message body. Returns a clean event, or raises InvalidEvent."""
    # Step 1: it must be valid JSON, and a JSON object (not null, not a list).
    try:
        message = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise InvalidEvent("invalid_json", str(error)) from None
    if not isinstance(message, dict):
        raise InvalidEvent("not_an_object", type(message).__name__)

    # Step 2: every message needs a registration number and a timestamp.
    registration_number = parse_registration_number(message.get("registrationNumber"))
    updated_at = parse_timestamp(message.get("updatedAt"))

    # Step 3: build the right kind of event.
    event_type = message.get("type")

    if event_type == "company-struck-off":
        return CompanyStruckOff(registration_number, updated_at)

    if event_type == "company-upserted":
        data = message.get("data")
        if not isinstance(data, dict):  # some messages send data as a string, or not at all
            raise InvalidEvent("invalid_data", f"expected an object, got {type(data).__name__}")
        company_name = clean_text(data.get("companyName"))
        if company_name is None:  # a company card can't be drawn without a name
            raise InvalidEvent("missing_company_name")
        return CompanyUpserted(
            registration_number=registration_number,
            updated_at=updated_at,
            company_name=company_name,
            nature_of_business=clean_text(data.get("natureOfBusiness")),
            state=normalise_state(data.get("state")),
            industry=clean_text(data.get("industry")),
        )

    raise InvalidEvent("unknown_type", repr(event_type))


def parse_registration_number(value: object) -> str:
    """Example: ' syn-001550 ' -> 'SYN-001550'. Anything that isn't a string in that shape is rejected."""
    if not isinstance(value, str):  # the feed sometimes sends null or a number
        raise InvalidEvent("invalid_registration_number", repr(value))
    cleaned = value.strip().upper()
    if not REGISTRATION_NUMBER.match(cleaned):
        raise InvalidEvent("invalid_registration_number", repr(value))
    return cleaned


def parse_timestamp(value: object) -> datetime:
    """Read `updatedAt` in any of the four formats the feed uses, and return it in UTC.

    "2026-08-14T09:00:00+08:00"  ISO with an offset
    "2026-08-14T01:00:00Z"       ISO in UTC
    "2026-08-14T09:00:00"        ISO with no offset -> we assume Malaysia time
    1786669200000                a number: epoch milliseconds (or seconds, if it's small)
    """
    if value is None:
        raise InvalidEvent("missing_updated_at")

    # Note: in Python, True/False count as numbers, so rule them out first.
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # Milliseconds are 1000x bigger than seconds. Anything above 100 billion can only be milliseconds.
        seconds = value / 1000 if value > 100_000_000_000 else value
        return datetime.fromtimestamp(seconds, UTC)

    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.strip())  # understands "+08:00" and "Z"
        except ValueError:
            raise InvalidEvent("invalid_updated_at", repr(value)) from None
        if parsed.tzinfo is None:  # no offset given
            parsed = parsed.replace(tzinfo=MALAYSIA_TIME)
        return parsed.astimezone(UTC)

    raise InvalidEvent("invalid_updated_at", repr(value))


def clean_text(value: object) -> str | None:
    """Example: '  Cafe   in  KL ' -> 'Cafe in KL'. Empty or non-text values become None."""
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.split())
    return cleaned or None


def normalise_state(value: object) -> str | None:
    """Example: 'SELANGOR' or 'selangor' -> 'Selangor'. An unrecognised state is kept as it is, not thrown away."""
    cleaned = clean_text(value)
    if cleaned is None:
        return None
    return STATE_BY_LOWERCASE.get(cleaned.lower(), cleaned)
