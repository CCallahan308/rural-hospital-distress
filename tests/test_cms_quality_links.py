"""The current CMS link is looked up by dataset ID, and anything odd is refused."""

import pytest

from src.data import acquire_cms_quality as acquire

GOOD = "https://data.cms.gov/provider-data/files/abc_1/Hospital.csv"


@pytest.fixture
def answer(monkeypatch):
    def set_links(*links):
        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return {"distribution": [{"downloadURL": link} for link in links]}

        monkeypatch.setattr(acquire.requests, "get", lambda url, timeout: Response())
    return set_links


def test_current_url(answer):
    answer(GOOD)
    assert acquire.current_url("xubh-q36u") == GOOD


@pytest.mark.parametrize("links", [(), (GOOD, GOOD), ("https://example.com/Hospital.csv",)])
def test_refuses_missing_ambiguous_or_foreign_links(answer, links):
    answer(*links)
    with pytest.raises(RuntimeError, match="expected one CSV link"):
        acquire.current_url("xubh-q36u")
