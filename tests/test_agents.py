"""Research agents (Google ADK) with a scripted model: routing, tools, owner isolation,
delegation to the researcher, citation parsing and the NLI gatekeeper."""
import json

import pytest
from django.urls import reverse
from google.adk.models import BaseLlm, LlmResponse
from google.genai import types
from pydantic import Field

from summarizer_app import agents
from summarizer_app.models import Summary

from .conftest import FakeVerifier
from .test_api import client, stranger, upload  # noqa: F401  (pytest fixtures)

pytestmark = pytest.mark.django_db


class ScriptedLlm(BaseLlm):
    """Plays a fixed script per agent: each model call pops the next part (a tool call or text)."""

    model: str = "scripted"
    script: dict = Field(default_factory=dict)
    seen: list = Field(default_factory=list)

    async def generate_content_async(self, llm_request, stream=False):
        instruction = str(llm_request.config.system_instruction or "")
        agent = "researcher" if "research assistant" in instruction else "coordinator"
        # What the model was shown last (a tool result or the user's request), for assertions.
        last = llm_request.contents[-1].parts[-1] if llm_request.contents else None
        self.seen.append((agent, last))
        yield LlmResponse(content=types.Content(role="model", parts=[self.script[agent].pop(0)]))


def call(name, **args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def text(value):
    return types.Part(text=value)


@pytest.fixture
def documents(client, stranger, pdfs, fake_models):  # noqa: F811
    for key in ("native", "many_pages"):
        assert upload(client, pdfs[key], length="short").status_code == 201
    assert upload(stranger, pdfs["native"], length="short", name="secret.pdf").status_code == 201
    return list(Summary.objects.exclude(original_filename="secret.pdf").order_by("-created_at"))


def research(client, question, **extra):  # noqa: F811
    return client.post(reverse("research"), data=json.dumps({"question": question, **extra}),
                       content_type="application/json")


# --- strategist -----------------------------------------------------------------------------

@pytest.mark.parametrize("question, count, expected", [
    ("How many trips were taken?", 1, "qa"),
    ("How many trips were taken?", 2, "agents"),
    ("Compare the funding of the two projects", 1, "agents"),
    ("List all deadlines", 1, "agents"),
])
def test_route(question, count, expected):
    assert agents.route(question, count) == expected


# --- the agent run ----------------------------------------------------------------------------

def test_agents_plan_delegate_cite_and_verify(documents):
    model = ScriptedLlm(script={
        "coordinator": [
            call("list_documents"),
            call("researcher", request="How many trips did riders make?"),
            text("Riders made 410,000 trips in 2024 [D2 p.1]. The fleet was INVENTED by aliens [D1 p.1]. "
                 "Both reports cover 2024."),
        ],
        "researcher": [
            call("search_documents", query="trips in 2024", documents=["D2"]),
            call("read_page", document="D2", page=1),
            text("Riders made 410,000 trips in 2024 [D2 p.1]."),
        ],
    })
    result = agents.run_agents("How many trips were made, and what else do the reports say?", documents,
                               model=model, verifier=FakeVerifier())
    tools_used = [s["tool"] for s in result.steps]
    assert tools_used[:2] == ["list_documents", "researcher"]
    assert "search_documents" in tools_used and "read_page" in tools_used
    first, invented, uncited = result.sentences
    assert first["citations"] == [{"document": str(documents[1].pk), "label": "D2", "page": 1}]
    assert first["verdict"] == "supported" and first["text"] == "Riders made 410,000 trips in 2024."
    assert invented["verdict"] == "unsupported"  # the gatekeeper catches it
    assert uncited["verdict"] == "uncited" and uncited["citations"] == []
    # The researcher saw search results as delimited, untrusted text.
    search_result = next(p for a, p in model.seen if a == "researcher" and p and p.function_response
                         and p.function_response.name == "search_documents")
    assert "<document>" in json.dumps(search_result.function_response.response)


def test_tools_only_see_the_owners_documents(documents):
    from asgiref.sync import async_to_sync

    tools = agents.DocumentTools(documents)
    listed = async_to_sync(tools.list_documents)()["documents"]
    assert {d["filename"] for d in listed} == {d.original_filename for d in documents}
    assert "secret.pdf" not in json.dumps(listed)
    assert "error" in async_to_sync(tools.read_page)("D9", 1)  # labels outside the owner's set do not exist
    assert "error" in async_to_sync(tools.read_page)("D1", 999)
    found = async_to_sync(tools.search_documents)("trips")["results"]
    assert found and all(r["source"].startswith(("[D1", "[D2")) for r in found)


# --- the endpoint -----------------------------------------------------------------------------

def test_single_document_question_takes_the_fast_path(client, documents):  # noqa: F811
    from .test_qa import FakeReranker

    import pdfsum.qa

    pdfsum.qa._reranker = FakeReranker()
    try:
        data = research(client, "How many trips did riders make in 2024?", documents=[str(documents[1].pk)]).json()
    finally:
        pdfsum.qa._reranker = None
    assert data["route"] == "qa" and "410,000" in data["answer"]
    assert data["sentences"][0]["citations"][0]["page"] == 1


def test_multi_part_question_on_one_document_lists_each_part(client, documents):  # noqa: F811
    from .test_qa import FakeReranker

    import pdfsum.qa

    pdfsum.qa._reranker = FakeReranker()
    try:
        data = research(client, "How many trips did riders make in 2024 and when was the lighthouse painted?",
                        documents=[str(documents[1].pk)]).json()
    finally:
        pdfsum.qa._reranker = None
    assert data["route"] == "qa" and len(data["parts"]) == 2
    trips, email = data["sentences"]
    assert trips["verdict"] == "supported" and trips["citations"][0]["page"] == 1
    assert email["verdict"] == "not_found" and email["citations"] == []
    assert [s["args"]["question"] for s in data["steps"]] == [p["question"] for p in data["parts"]]


def test_several_documents_need_gemini(client, documents, env_settings):  # noqa: F811
    env_settings(GEMINI_API_KEY=None)
    response = research(client, "Compare the two documents")
    assert response.status_code == 400 and response.json()["code"] == "gemini_off"


def test_agent_route_through_the_api(client, documents, env_settings, monkeypatch):  # noqa: F811
    env_settings(GEMINI_API_KEY="test-key")
    model = ScriptedLlm(script={"coordinator": [call("list_documents"), text("Riders made 410,000 trips [D2 p.1].")],
                                "researcher": []})
    monkeypatch.setattr(agents, "default_model", lambda: model)
    monkeypatch.setattr("pdfsum.pipeline.get_verifier", lambda: FakeVerifier())
    data = research(client, "Compare the two documents").json()
    assert data["route"] == "agents" and data["sentences"][0]["verdict"] == "supported"
    assert [d["label"] for d in data["documents"]] == ["D1", "D2"]


def test_other_peoples_documents_cannot_be_requested(stranger, documents):  # noqa: F811
    response = research(stranger, "Compare", documents=[str(documents[0].pk)])
    assert response.status_code == 404 and response.json()["code"] == "no_documents"


def test_validation(client, documents):  # noqa: F811
    assert research(client, "  ").status_code == 400
    assert research(client, "x" * 501).status_code == 400
    assert research(client, "Compare", documents=["not-a-uuid"]).status_code == 400
    assert client.get(reverse("research")).status_code == 405
