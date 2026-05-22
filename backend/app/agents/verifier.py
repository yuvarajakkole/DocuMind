from openai import AsyncOpenAI
from app.core.config import settings
import json

client = AsyncOpenAI(api_key=settings.openai_api_key)

VERIFIER_PROMPT = """You are a strict factual verifier. Check if the given answer is fully supported by the source chunks.

Source chunks:
{sources}

Answer to verify:
{answer}

Respond ONLY with a JSON object:
{{
  "is_supported": true/false,
  "confidence": 0.0-1.0,
  "corrected_answer": "corrected answer if not supported, else same as original"
}}"""

async def verifier_node(state: dict) -> dict:
    if not state.get("raw_answer") or not state.get("chunks"):
        return {**state, "verified_answer": state.get("raw_answer"), "confidence": 0.0, "verified": False}
    context = "\n\n---\n\n".join(c["text"] for c in state["chunks"])
    try:
        response = await client.chat.completions.create(
            model=settings.openai_model,
            messages=[{
                "role": "user",
                "content": VERIFIER_PROMPT.format(sources=context, answer=state["raw_answer"])
            }],
            temperature=0,
            response_format={"type": "json_object"},
        )
        result = json.loads(response.choices[0].message.content)
        return {
            **state,
            "verified_answer": result.get("corrected_answer", state["raw_answer"]),
            "confidence": result.get("confidence", 0.5),
            "verified": result.get("is_supported", False),
        }
    except Exception:
        return {**state, "verified_answer": state["raw_answer"], "confidence": 0.5, "verified": False}
