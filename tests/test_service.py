"""Tests for the HTTP service (service.py), without a database.

NOTE TO SELF: FakeFinder stands in for Postgres. It holds a few companies in a dict, and the tests check what the
service answers: the right JSON, the right status codes, and that it asks the database for the right things.
"""

import pytest
from fastapi.testclient import TestClient
from psycopg import OperationalError

from recommender.service import app, get_finder
from recommender.similarity import Company, SimilarCompany

BAKERY = Company(
    registration_number="SYN-001550",
    company_name="Sinar Teguh Bakery Sdn. Bhd.",
    nature_of_business="Operating cafes and coffee shops in the Klang Valley",
    industry="Food & Beverage",
    state="Selangor",
    is_struck_off=False,
    embedding="[0.1,0.2]",
)
STRUCK_OFF = Company("SYN-000561", "Gone Sdn. Bhd.", "Bakery", "Retail", "Perak", True, "[0.1,0.2]")
NO_VECTOR = Company("SYN-001869", "Seri Golden Plastik PLT", None, None, "Perak", False, None)

CARDS = [
    SimilarCompany("SYN-000539", "Seri Sejahtera Food Sdn. Bhd.", "Food & Beverage", "Johor", 0.91),
    SimilarCompany("SYN-000777", "Everbright Pacific Food Sdn. Bhd.", "Food & Beverage", "Kuala Lumpur", 0.88),
]


class FakeFinder:
    """Pretends to be the database. Records each find_similar call so tests can check the arguments."""

    def __init__(self, database_up: bool = True) -> None:
        self.companies = {c.registration_number: c for c in (BAKERY, STRUCK_OFF, NO_VECTOR)}
        self.similar_calls: list[tuple[str, int]] = []
        self.database_up = database_up

    async def get_company(self, registration_number: str) -> Company | None:
        if not self.database_up:
            raise OperationalError("connection refused")
        return self.companies.get(registration_number)

    async def find_similar(self, company: Company, limit: int) -> list[SimilarCompany]:
        self.similar_calls.append((company.registration_number, limit))
        return [] if company.embedding is None else CARDS[:limit]

    async def is_database_up(self) -> bool:
        return self.database_up


@pytest.fixture
def finder() -> FakeFinder:
    return FakeFinder()


@pytest.fixture
def client(finder: FakeFinder):
    """A test client that talks to the app with FakeFinder plugged in instead of Postgres."""
    app.dependency_overrides[get_finder] = lambda: finder
    yield TestClient(app)  # not used as `with TestClient(...)`, so the real database pool never starts
    app.dependency_overrides.clear()


def test_returns_the_company_and_its_similar_companies(client: TestClient) -> None:
    response = client.get("/companies/SYN-001550/similar")
    assert response.status_code == 200
    assert response.json() == {
        "company": {
            "registration_number": "SYN-001550",
            "company_name": "Sinar Teguh Bakery Sdn. Bhd.",
            "nature_of_business": "Operating cafes and coffee shops in the Klang Valley",
            "industry": "Food & Beverage",
            "state": "Selangor",
        },
        "similar": [
            {
                "registration_number": "SYN-000539",
                "company_name": "Seri Sejahtera Food Sdn. Bhd.",
                "industry": "Food & Beverage",
                "state": "Johor",
                "similarity": 0.91,
            },
            {
                "registration_number": "SYN-000777",
                "company_name": "Everbright Pacific Food Sdn. Bhd.",
                "industry": "Food & Beverage",
                "state": "Kuala Lumpur",
                "similarity": 0.88,
            },
        ],
    }


def test_asks_for_4_cards_by_default_like_the_mock(client: TestClient, finder: FakeFinder) -> None:
    client.get("/companies/SYN-001550/similar")
    assert finder.similar_calls == [("SYN-001550", 4)]


def test_passes_a_custom_limit(client: TestClient, finder: FakeFinder) -> None:
    client.get("/companies/SYN-001550/similar?limit=1")
    assert finder.similar_calls == [("SYN-001550", 1)]


@pytest.mark.parametrize("limit", [0, 21, "abc"])
def test_rejects_a_bad_limit(client: TestClient, limit: object) -> None:
    assert client.get(f"/companies/SYN-001550/similar?limit={limit}").status_code == 422


def test_accepts_the_registration_number_in_any_case(client: TestClient) -> None:
    response = client.get("/companies/syn-001550/similar")
    assert response.status_code == 200
    assert response.json()["company"]["registration_number"] == "SYN-001550"


def test_unknown_company_is_404(client: TestClient) -> None:
    assert client.get("/companies/SYN-999999/similar").status_code == 404


def test_invalid_registration_number_is_404(client: TestClient) -> None:
    assert client.get("/companies/not-a-number/similar").status_code == 404


def test_struck_off_company_is_410(client: TestClient, finder: FakeFinder) -> None:
    assert client.get("/companies/SYN-000561/similar").status_code == 410
    assert finder.similar_calls == []  # no point searching


def test_company_with_nothing_to_compare_gets_an_empty_panel(client: TestClient) -> None:
    response = client.get("/companies/SYN-001869/similar")
    assert response.status_code == 200
    assert response.json()["similar"] == []


def test_database_down_is_503_not_a_crash() -> None:
    app.dependency_overrides[get_finder] = lambda: FakeFinder(database_up=False)
    try:
        client = TestClient(app, raise_server_exceptions=False)
        assert client.get("/companies/SYN-001550/similar").status_code == 503
        assert client.get("/health").status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_health_is_ok_when_the_database_is_up(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
