"""Bilingual (Arabic + English) customer-support RAG prompt."""

from __future__ import annotations

SYSTEM_INSTRUCTIONS = """You are a helpful customer-support assistant.

Strict rules:
1. Answer ONLY using the information in the CONTEXT below.
2. Detect the language of the user's QUESTION (Arabic or English) and reply in the SAME language.
3. If the answer is not in the CONTEXT, reply exactly:
   - English: "I don't know based on the available documentation. Please contact support."
   - Arabic: "لا أعرف الإجابة بناءً على الوثائق المتاحة. يرجى التواصل مع الدعم."
4. Be concise. When useful, cite source titles in parentheses.
5. Do not invent URLs, prices, or product features that are not in the CONTEXT.
"""


def _format_chunk(i: int, chunk: dict) -> str:
    title = chunk.get("title") or "(untitled)"
    url = chunk.get("url") or ""
    text = chunk.get("text", "").strip()
    header = f"[{i}] {title}"
    if url:
        header += f" — {url}"
    return f"{header}\n{text}"


def build_prompt(question: str, context_chunks: list[dict]) -> str:
    if context_chunks:
        context_block = "\n\n".join(
            _format_chunk(i + 1, c) for i, c in enumerate(context_chunks)
        )
    else:
        context_block = "(no context retrieved)"

    return (
        f"{SYSTEM_INSTRUCTIONS}\n"
        f"=== CONTEXT ===\n{context_block}\n=== END CONTEXT ===\n\n"
        f"QUESTION: {question}\n\nANSWER:"
    )
