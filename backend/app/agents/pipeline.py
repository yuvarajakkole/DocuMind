from typing import TypedDict, Optional, List
from langgraph.graph import StateGraph, END
from app.agents.extractor import extractor_node
from app.agents.analyst import analyst_node
from app.agents.verifier import verifier_node

class AgentState(TypedDict):
    document_id: str
    question: str
    chunks: Optional[List[dict]]
    raw_answer: Optional[str]
    source_chunks: Optional[List[str]]
    verified_answer: Optional[str]
    confidence: Optional[float]
    verified: Optional[bool]
    error: Optional[str]

def should_verify(state: AgentState) -> str:
    if state.get("error"):
        return END
    return "verifier"

def build_pipeline() -> StateGraph:
    workflow = StateGraph(AgentState)
    workflow.add_node("extractor", extractor_node)
    workflow.add_node("analyst", analyst_node)
    workflow.add_node("verifier", verifier_node)
    workflow.set_entry_point("extractor")
    workflow.add_edge("extractor", "analyst")
    workflow.add_conditional_edges("analyst", should_verify, {"verifier": "verifier", END: END})
    workflow.add_edge("verifier", END)
    return workflow.compile()

pipeline = build_pipeline()

async def run_qa(document_id: str, question: str) -> dict:
    initial_state: AgentState = {
        "document_id": document_id,
        "question": question,
        "chunks": None,
        "raw_answer": None,
        "source_chunks": None,
        "verified_answer": None,
        "confidence": None,
        "verified": None,
        "error": None,
    }
    final_state = await pipeline.ainvoke(initial_state)
    return {
        "answer": final_state.get("verified_answer") or final_state.get("raw_answer"),
        "confidence": final_state.get("confidence", 0.0),
        "verified": final_state.get("verified", False),
        "sources": final_state.get("source_chunks", []),
        "error": final_state.get("error"),
    }
