from typing import Dict

# Simple prompt builder utility. Keep prompts here so migrating to RAG later is easy.

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer concisely and clearly. "
)


def build_prompt(user_question: str, **context: Dict[str, str]) -> str:
    """Build a prompt string for the LLM.

    Keep it simple: system prompt + question. In future, add context chunks for RAG.
    """
    parts = [SYSTEM_PROMPT.strip(), "\n\n"]
    # If we pass context in the future we can append it here (RAG)
    for k, v in context.items():
        parts.append(f"[{k}] {v}\n")

    parts.append("User: \n")
    parts.append(user_question.strip())
    return "\n".join(parts)
