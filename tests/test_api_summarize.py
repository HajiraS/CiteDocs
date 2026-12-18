"""/summarize outcomes that the main API tests do not reach."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import LLMUnavailableError
from app.main import create_app
from app.retriever import Retriever
from tests.corpus import DHCP_QUESTION, OFF_TOPIC_QUESTION
from tests.fakes import FakeLLM


def client_for(settings: Settings, retriever: Retriever, llm: FakeLLM) -> TestClient:
    return TestClient(create_app(settings, retriever, llm))


def test_llm_outage_on_summarize_becomes_a_503(settings: Settings, retriever: Retriever):
    llm = FakeLLM(LLMUnavailableError("The language model is temporarily unavailable."))
    response = client_for(settings, retriever, llm).post("/summarize", json={"topic": DHCP_QUESTION})
    assert response.status_code == 503
    assert "temporarily unavailable" in response.json()["detail"]


def test_off_topic_summary_is_not_answered_and_never_calls_the_llm(
    settings: Settings, retriever: Retriever
):
    llm = FakeLLM("should never be used")
    response = client_for(settings, retriever, llm).post(
        "/summarize", json={"topic": OFF_TOPIC_QUESTION}
    )
    body = response.json()
    assert response.status_code == 200
    assert body["answered"] is False and body["bullets"] == []
    assert llm.calls == []
