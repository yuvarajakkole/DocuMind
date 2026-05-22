from openai import AsyncOpenAI
from app.core.config import settings

client = AsyncOpenAI(api_key=settings.openai_api_key)

ANALYST_PROMPT = """You are a precise document analyst. Answer the question using ONLY the provided context chunks.
If the answer is not in the context, say "I cannot find this information in the document."

Context:
{context}

Question: {question}

Answer:"""

async def analyst_node(state: dict) -> dict:
    if state.get("error") or not state.get("chunks"):
        return {**state, "error": state.get("error", "No chunks available")}
    context = "\n\n---\n\n".join(c["text"] for c in state["chunks"])
    source_refs = [f"page {c['metadata'].get('page', '?')}" for c in state["chunks"]]
    try:
        response = await client.chat.completions.create(
            model=settings.openai_model,
            messages=[{
                "role": "user",
                "content": ANALYST_PROMPT.format(context=context, question=state["question"])
            }],
            temperature=0,
        )
        raw_answer = response.choices[0].message.content
        return {**state, "raw_answer": raw_answer, "source_chunks": source_refs}
    except Exception as e:
        return {**state, "error": str(e)}
