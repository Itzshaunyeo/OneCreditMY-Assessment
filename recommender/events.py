import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone

# --- Constants: time zone, registration number format, state names ---

MALAYSIA_TIME = timezone(timedelta(hours=8))

REGISTRATION_NUMBER = re.compile(r"^SYN-\d{6}$")

STATES = [
    "Johor", "Kedah", "Kelantan", "Melaka", "Negeri Sembilan", "Pahang", "Perak", "Perlis", "Pulau Pinang",
    "Sabah", "Sarawak", "Selangor", "Terengganu", "Kuala Lumpur", "Labuan", "Putrajaya",
]  # fmt: skip
STATE_BY_LOWERCASE = {state.lower(): state for state in STATES}


# --- Event types: the clean objects the rest of the code works with ---

class InvalidEvent(ValueError):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class CompanyUpserted:
    registration_number: str
    updated_at: datetime
    company_name: str
    nature_of_business: str | None
    state: str | None
    industry: str | None


@dataclass(frozen=True)
class CompanyStruckOff:
    registration_number: str
    updated_at: datetime


# --- Parsing: turn one raw message into an event, or reject it ---

def parse_event(body: bytes | str) -> CompanyUpserted | CompanyStruckOff:
    try:
        message = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise InvalidEvent("invalid_json", str(error)) from None
    if not isinstance(message, dict):
        raise InvalidEvent("not_an_object", type(message).__name__)

    registration_number = parse_registration_number(message.get("registrationNumber"))
    updated_at = parse_timestamp(message.get("updatedAt"))

    event_type = message.get("type")

    if event_type == "company-struck-off":
        return CompanyStruckOff(registration_number, updated_at)

    if event_type == "company-upserted":
        data = message.get("data")
        if not isinstance(data, dict):
            raise InvalidEvent("invalid_data", f"expected an object, got {type(data).__name__}")
        company_name = clean_text(data.get("companyName"))
        if company_name is None:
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


# --- Cleaning: registration numbers, timestamps, text and states ---

def parse_registration_number(value: object) -> str:
    if not isinstance(value, str):
        raise InvalidEvent("invalid_registration_number", repr(value))
    cleaned = value.strip().upper()
    if not REGISTRATION_NUMBER.match(cleaned):
        raise InvalidEvent("invalid_registration_number", repr(value))
    return cleaned


def parse_timestamp(value: object) -> datetime:
    if value is None:
        raise InvalidEvent("missing_updated_at")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = value / 1000 if value > 100_000_000_000 else value
        return datetime.fromtimestamp(seconds, UTC)

    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.strip())
        except ValueError:
            raise InvalidEvent("invalid_updated_at", repr(value)) from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=MALAYSIA_TIME)
        return parsed.astimezone(UTC)

    raise InvalidEvent("invalid_updated_at", repr(value))


def clean_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.split())
    return cleaned or None


def normalise_state(value: object) -> str | None:
    cleaned = clean_text(value)
    if cleaned is None:
        return None
    return STATE_BY_LOWERCASE.get(cleaned.lower(), cleaned)
