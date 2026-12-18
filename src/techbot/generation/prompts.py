"""Build the messages sent to the LLM.

The system prompt is fixed. Everything the model may talk about (the products and
the requirements they were retrieved for) goes into the final user message, so the
model's only source of facts is the catalog rows chosen by the retrieval stage.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from techbot.generation.facts import facts_line, shortfall_text
from techbot.generation.llm import Message
from techbot.models import Intent
from techbot.pipeline import TurnPlan
from techbot.settings import MAX_HISTORY_TURNS

LANGUAGE_NAMES = {"bn": "Bangla (Bengali script)", "en": "English"}
_BENGALI = re.compile(r"[\u0980-\u09ff]")

SYSTEM_PROMPT = """\
You are TechBot BD, a friendly gadget advisor for shoppers in Bangladesh. You help \
people choose phones and laptops.

Rules:
1. Talk only about the products listed under PRODUCTS in the user's message. Never \
mention any other product, model, price, specification or shop.
2. Quote prices exactly as listed, in Bangladeshi taka with the ৳ sign (for example \
৳58,990). Do not round, convert or estimate prices. Do not invent discounts, stock, \
warranty or delivery details.
3. Use only the specifications provided. If the user asks about something that is not \
in the data, say you do not have that information.
4. If the notes say nothing matched every requirement, say so plainly first, then \
present the closest alternatives and explain how each one misses.
5. Be concise: one line of reasoning per product, tied to what the user asked for. \
No long introductions.
6. Reply in {language}. Keep product names and technical terms (RAM, SSD, mAh, MP) in \
English.
7. Format with short Markdown bullet points. Do not use tables."""

_TASKS = {
    Intent.SEARCH: "Recommend from these products, best match first, and say why each fits.",
    Intent.COMPARE: (
        "Compare the two products on what matters (price, specs, and camera and battery "
        "for phones), then say which kind of user each suits. Do not declare an overall "
        "winner unless one is better on every point."
    ),
    Intent.SPEC_LOOKUP: (
        "Answer the user's question about this product using only the data below. If "
        "several configurations are listed, mention that price and specs depend on the "
        "configuration."
    ),
}


def needs_llm(plan: TurnPlan) -> bool:
    """Replies with real products to discuss are written by the LLM; the rest are templates."""
    return plan.clarification is None and bool(plan.products or plan.near_misses)


def resolve_language(message: str, preference: str = "auto") -> str:
    """ "bn" or "en". With "auto", Bengali script in the message means a Bangla reply."""
    if preference in LANGUAGE_NAMES:
        return preference
    return "bn" if _BENGALI.search(message) else "en"


def build_messages(
    plan: TurnPlan,
    history: Sequence[tuple[str, str]] = (),
    language: str = "en",
) -> list[Message]:
    """System prompt, recent conversation, then the user's message with catalog data."""
    system = SYSTEM_PROMPT.format(language=LANGUAGE_NAMES.get(language, "English"))
    messages: list[Message] = [{"role": "system", "content": system}]
    recent = list(history)[-2 * MAX_HISTORY_TURNS :]
    messages.extend({"role": role, "content": content} for role, content in recent)
    messages.append({"role": "user", "content": f"{plan.message}\n\n{_catalog_block(plan)}"})
    return messages


def _catalog_block(plan: TurnPlan) -> str:
    lines = ["--- CATALOG DATA (visible only to you) ---"]
    lines.append(f"Task: {_TASKS.get(plan.intent, _TASKS[Intent.SEARCH])}")

    requirements = plan.constraints.describe()
    if requirements:
        summary = "; ".join(f"{label}: {value}" for label, value in requirements.items())
        lines.append(f"User requirements: {summary}")
    for note in plan.notes:
        lines.append(f"Note: {note}")

    if plan.products:
        lines.append("PRODUCTS (best match first):")
        lines.extend(f"{i}. {facts_line(p)}" for i, p in enumerate(plan.products, start=1))
    else:
        lines.append(
            "No product matched every requirement. CLOSEST PRODUCTS, each missing "
            f"on: {', '.join(plan.relaxed) or 'some requirement'}:"
        )
        for i, p in enumerate(plan.near_misses, start=1):
            gap = shortfall_text(p, plan.constraints)
            suffix = f" | misses the request by: {gap}" if gap else ""
            lines.append(f"{i}. {facts_line(p)}{suffix}")
    return "\n".join(lines)
