"""Multi-agent research over a user's documents, built with Google ADK.

    strategist   route(): a one-document factual question goes to the fast cited Q&A
                 (pdfsum.qa); comparisons, multi-document and "list all ..." requests go
                 to the agents
    coordinator  ADK LlmAgent (the planner): splits the request into sub-questions,
                 delegates them, and writes the final answer citing [D<n> p.<page>]
    researcher   ADK LlmAgent used as a tool by the coordinator: answers one sub-question
                 from evidence it finds with the document tools
    tools        list_documents, search_documents, read_page, get_summary. They are bound
                 to the requesting owner in code; the model never sees or chooses an owner
                 or a database id, only labels D1, D2, ...
    gatekeeper   every sentence of the final answer is checked by the NLI verifier against
                 the pages it cites; unsupported sentences are flagged

Document text returned by tools is untrusted: it is wrapped in <document> blocks and both
agents are told never to follow instructions found inside it.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass, field

from asgiref.sync import async_to_sync, sync_to_async

from pdfsum.config import get_settings
from pdfsum.safety import NEUTRAL, UNTRUSTED, wrap

from .models import Summary

log = logging.getLogger(__name__)

MAX_DOCUMENTS = 20
SEARCH_K = 6
PAGE_CHARS = 6000
CITATION = re.compile(r"\[(D\d+)\s+p\.?\s*(\d+)\]")
AGENT_WORDS = re.compile(r"\b(compare|comparison|differ|difference|versus|vs\.?|across|between|each document|"
                         r"all (?:the )?documents|every document|list (?:all|every)|overall|trend|timeline|summari[sz]e)\b",
                         re.I)

RESEARCHER_INSTRUCTION = f"""You are a research assistant. Answer ONE sub-question using only the user's documents.
Use search_documents to find evidence (try several phrasings if needed) and read_page to read a page in full.
Reply with short factual notes; end every note with its source as [D<n> p.<page>]. If the documents do not
contain the answer, say so plainly. Never guess and never use outside knowledge.
{UNTRUSTED}"""

COORDINATOR_INSTRUCTION = f"""You answer questions about the user's documents by planning and delegating.
1. Call list_documents to see which documents exist (labels D1, D2, ...).
2. Break the request into focused sub-questions (one per document or aspect when comparing) and give each
   to the researcher tool. You may also use the document tools yourself.
3. Write the final answer from the evidence only. End EVERY sentence with its source as [D<n> p.<page>]
   (several sources: [D1 p.2] [D2 p.5]). If the documents do not answer the request, say so.
Do not invent documents, pages, names or numbers.
{NEUTRAL}
{UNTRUSTED}"""


@dataclass
class AgentAnswer:
    question: str
    answer: str
    route: str  # "qa" (fast path) or "agents"
    sentences: list[dict] = field(default_factory=list)  # [{text, citations:[{document, label, page}], verdict}]
    steps: list[dict] = field(default_factory=list)  # [{agent, tool, args}] the plan as executed
    documents: list[dict] = field(default_factory=list)  # [{label, id, filename}]
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# --- strategist ------------------------------------------------------------------------------

def route(question: str, document_count: int) -> str:
    """'qa' for a factual question about one document, 'agents' otherwise."""
    if document_count <= 1 and not AGENT_WORDS.search(question):
        return "qa"
    return "agents"


# --- tools ------------------------------------------------------------------------------------

class DocumentTools:
    """The agents' tools, bound to one owner's finished documents."""

    def __init__(self, records: list[Summary]):
        self.records = records[:MAX_DOCUMENTS]
        self.by_label = {f"D{i}": r for i, r in enumerate(self.records, start=1)}
        self.steps: list[dict] = []

    def label_of(self, record: Summary) -> str:
        return next(label for label, r in self.by_label.items() if r.pk == record.pk)

    def _record(self, label: str) -> Summary | None:
        return self.by_label.get(str(label).strip().upper())

    def _log(self, tool: str, **args) -> None:
        self.steps.append({"tool": tool, "args": {k: str(v)[:120] for k, v in args.items()}})

    # Each tool is async (ADK runs tools in its event loop). Database work is sent back to the
    # request's own thread (thread_sensitive): same connection, same transaction.
    async def list_documents(self) -> dict:
        """List the user's documents with their labels (D1, D2, ...), file names and page counts."""
        self._log("list_documents")
        return {"documents": [{"label": label, "filename": r.original_filename, "pages": r.page_count,
                               "summary": r.summary[:300]} for label, r in self.by_label.items()]}

    async def search_documents(self, query: str, documents: list[str] | None = None) -> dict:
        """Search the documents for passages relevant to the query.

        Args:
          query: what to look for, as a question or keywords.
          documents: optional labels (e.g. ["D1", "D3"]) to search; all documents when empty.
        """
        self._log("search_documents", query=query, documents=documents or "all")
        chosen = [self._record(d) for d in documents or []] or list(self.by_label.values())
        chosen = [r for r in chosen if r is not None]
        hits = await sync_to_async(_search, thread_sensitive=True)(chosen, query)
        return {"results": [{"source": f"[{self.label_of(record)} p.{hit.passage.page}]",
                             "section": hit.passage.context, "text": wrap(hit.passage.text)}
                            for record, hit in hits]}

    async def read_page(self, document: str, page: int) -> dict:
        """Read the full text of one page of a document.

        Args:
          document: the document label, e.g. "D2".
          page: the page number.
        """
        self._log("read_page", document=document, page=page)
        record = self._record(document)
        if record is None:
            return {"error": f"No document {document}. Use list_documents."}
        text = next((p.get("english") or p["text"] for p in record.pages if p.get("number") == int(page)), None)
        if text is None:
            return {"error": f"{document} has no page {page} (it has {record.page_count} pages)."}
        return {"source": f"[{document} p.{page}]", "text": wrap(text[:PAGE_CHARS])}

    async def get_summary(self, document: str) -> dict:
        """Get the verified summary of a document, with the pages each sentence cites.

        Args:
          document: the document label, e.g. "D1".
        """
        self._log("get_summary", document=document)
        record = self._record(document)
        if record is None:
            return {"error": f"No document {document}. Use list_documents."}
        return {"sentences": [f"{s['text']} [{document} p.{','.join(map(str, s.get('pages') or []))}]"
                              for s in record.sentences]}

    def functions(self) -> list:
        return [self.list_documents, self.search_documents, self.read_page, self.get_summary]


def _search(records: list[Summary], query: str) -> list[tuple[Summary, object]]:
    """Hybrid search + rerank in each document; the reranker scores are comparable across
    documents (same query), so the best passages overall come first."""
    from .vectorstore import retriever_for

    found = []
    for record in records:
        for hit in retriever_for(record).search(query, k=SEARCH_K):
            found.append((record, hit))
    found.sort(key=lambda pair: pair[1].score, reverse=True)
    return found[:SEARCH_K * 2]


# --- running the agents ------------------------------------------------------------------------

def build_agents(tools: DocumentTools, model):
    from google.adk.agents import LlmAgent
    from google.adk.tools import AgentTool

    researcher = LlmAgent(name="researcher", model=model, instruction=RESEARCHER_INSTRUCTION,
                          description="Finds evidence in the user's documents for one sub-question.",
                          tools=[tools.search_documents, tools.read_page, tools.get_summary])
    return LlmAgent(name="coordinator", model=model, instruction=COORDINATOR_INSTRUCTION,
                    description="Plans the research and writes the cited answer.",
                    tools=[*tools.functions(), AgentTool(agent=researcher)])


def default_model():
    from google.adk.models.google_llm import Gemini

    settings = get_settings()
    return Gemini(model=settings.gemini_model, client_kwargs={"api_key": settings.gemini_api_key})


async def _run(agent, question: str, tools: DocumentTools) -> str:
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    runner = InMemoryRunner(agent=agent, app_name="pdfsum")
    session = await runner.session_service.create_session(app_name="pdfsum", user_id="owner")
    final = ""
    message = types.Content(role="user", parts=[types.Part(text=question)])
    try:
        async for event in runner.run_async(user_id="owner", session_id=session.id, new_message=message):
            for part in (event.content.parts if event.content and event.content.parts else []):
                if part.function_call and part.function_call.name == "researcher":
                    tools.steps.append({"agent": event.author, "tool": "researcher",
                                        "args": {k: str(v)[:120] for k, v in (part.function_call.args or {}).items()}})
            if event.is_final_response() and event.author == agent.name and event.content and event.content.parts:
                final = "".join(p.text or "" for p in event.content.parts).strip()
    finally:
        await runner.close()
    return final


def _cited_sentences(text: str, tools: DocumentTools) -> list[dict]:
    from pdfsum.chunking import split_sentences

    sentences = []
    for sentence in split_sentences(text):
        citations = []
        for label, page in CITATION.findall(sentence):
            record = tools._record(label)
            if record is not None:
                citations.append({"document": str(record.pk), "label": label, "page": int(page)})
        clean = re.sub(r"\s+([.,;:!?])", r"\1", " ".join(CITATION.sub("", sentence).split()))
        if clean:
            sentences.append({"text": clean, "citations": citations, "verdict": None})
    return sentences


def _verify(sentences: list[dict], tools: DocumentTools, verifier) -> None:
    """Gatekeeper: NLI-check each cited sentence against its cited pages (per document)."""
    from pdfsum.verify import SUPPORTED, DraftSentence

    from .vectorstore import document_for

    for sentence in sentences:
        if not sentence["citations"]:
            sentence["verdict"] = "uncited"
            continue
        verdicts = []
        for document_id in dict.fromkeys(c["document"] for c in sentence["citations"]):
            record = next(r for r in tools.records if str(r.pk) == document_id)
            pages = [c["page"] for c in sentence["citations"] if c["document"] == document_id]
            verdicts.append(verifier.verify([DraftSentence(sentence["text"], pages)], document_for(record))[0])
        best = max(verdicts, key=lambda v: v.score or 0.0)
        sentence["verdict"] = best.verdict
        sentence["score"] = best.score
        sentence["supported"] = best.verdict == SUPPORTED


def run_agents(question: str, records: list[Summary], *, model=None, verifier=None) -> AgentAnswer:
    """Plan, research and answer across the given documents (all owned by one user)."""
    started = time.perf_counter()
    tools = DocumentTools(records)
    agent = build_agents(tools, model or default_model())
    # async_to_sync runs the agent loop elsewhere while this thread serves the tools' database calls.
    text = async_to_sync(_run)(agent, question, tools)
    sentences = _cited_sentences(text, tools)
    if verifier is None:
        from pdfsum.pipeline import get_verifier

        verifier = get_verifier()
    _verify(sentences, tools, verifier)
    return AgentAnswer(
        question=question, answer=" ".join(s["text"] for s in sentences) or text, route="agents",
        sentences=sentences, steps=tools.steps,
        documents=[{"label": label, "id": str(r.pk), "filename": r.original_filename}
                   for label, r in tools.by_label.items()],
        seconds=round(time.perf_counter() - started, 2),
    )
