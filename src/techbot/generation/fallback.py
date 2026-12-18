"""Template replies: deterministic, offline, and always consistent with the data.

These are used when no LLM is configured, when an LLM call fails, when the grounding
guard rejects an LLM reply, and for messages that need no language model at all
(greetings, clarifying questions). Because every number comes straight from the
catalog rows in the plan, a template reply can never contain a wrong price.
"""

from __future__ import annotations

from techbot.generation.facts import key_specs, money, shortfall
from techbot.models import Constraints, Intent, Product
from techbot.nlp.normalize import normalize_tokens
from techbot.pipeline import AMBIGUOUS_PRODUCT, MISSING_PRODUCT, TurnPlan

TEXT: dict[str, dict[str, str]] = {
    "en": {
        "hello": (
            "Hello! I'm TechBot BD. Tell me your budget, a brand, or what you'll use it for, "
            "and I'll find phones or laptops from the catalog."
        ),
        "thanks": "You're welcome! Ask me anything else about phones or laptops.",
        "bye": "Goodbye! Come back whenever you need help choosing a gadget.",
        "help": (
            "Here is what I can do:\n"
            "- Find phones and laptops by budget, brand or use (for example "
            "*gaming laptop under 100k*)\n"
            "- Compare two models (*Galaxy S25 FE vs iPhone 17e*)\n"
            "- Look up a model's price and specs\n\n"
            "You can write in Bangla, Banglish or English."
        ),
        "unclear": (
            "I couldn't find a phone or laptop request in that. Tell me a budget, a brand, "
            "or what you need it for, for example *best camera phone under 40k*."
        ),
        "ambiguous": 'More than one model matches "{subject}". Which one do you mean?',
        "missing": (
            'I couldn\'t find "{subject}" in the catalog. Try the full model name, '
            "or ask me to search by budget instead."
        ),
        "results_one": "Here is the best option for you:",
        "results": "Here are the {n} best options for you:",
        "results_hint": (
            "Tell me your budget, a brand, or what you'll use it for and I can narrow it down."
        ),
        "near_intro": (
            "I couldn't find anything that meets all your requirements. "
            "These are the closest options, though they miss on something:"
        ),
        "near_hint": (
            "Raise the budget a little or relax a requirement and I can show better matches."
        ),
        "over_budget": "{amount} over your budget",
        "under_floor": "{amount} below your minimum price",
        "ram_gap": "{have}GB RAM, you asked for at least {want}GB",
        "storage_gap": "{have}GB storage, you asked for at least {want}GB",
        "none": (
            "I couldn't find any product for that. Try a slightly higher budget "
            "or fewer requirements."
        ),
        "compare_title": "{a} vs {b}",
        "differences": "Key differences:",
        "cheaper": "{name} is {diff} cheaper.",
        "same_price": "Both cost the same.",
        "has": "{name} has {what} ({high} vs {low}).",
        "spec_ram": "more RAM",
        "spec_storage": "more storage",
        "spec_camera": "a higher-megapixel main camera",
        "spec_battery": "a bigger battery",
        "spec_display": "a larger display",
        "compare_hint": "Tell me what you'll use it for and I can say which suits you better.",
        "lookup_title": "{name}:",
        "lookup_variants": (
            "This model comes in several configurations, so price and specs can differ."
        ),
    },
    "bn": {
        "hello": (
            "হ্যালো! আমি TechBot BD। বাজেট, ব্র্যান্ড বা কী কাজে ব্যবহার করবেন জানালে "
            "আমি ক্যাটালগ থেকে ফোন বা ল্যাপটপ খুঁজে দেব।"
        ),
        "thanks": "আপনাকেও ধন্যবাদ! ফোন বা ল্যাপটপ নিয়ে আরও কিছু জানতে চাইলে বলুন।",
        "bye": "ধন্যবাদ! গ্যাজেট বাছাইয়ে সাহায্য লাগলে আবার আসবেন।",
        "help": (
            "আমি যা করতে পারি:\n"
            "- বাজেট, ব্র্যান্ড বা ব্যবহার অনুযায়ী ফোন ও ল্যাপটপ খুঁজে দেওয়া "
            "(যেমন: *৬০ হাজারের মধ্যে গেমিং ল্যাপটপ*)\n"
            "- দুটি মডেলের তুলনা করা (*Galaxy S25 FE vs iPhone 17e*)\n"
            "- কোনো মডেলের দাম ও স্পেক জানানো\n\n"
            "বাংলা, বাংলিশ বা ইংরেজি, যেভাবে খুশি লিখুন।"
        ),
        "unclear": (
            "আপনার বার্তায় ফোন বা ল্যাপটপের কোনো চাহিদা পাইনি। বাজেট, ব্র্যান্ড বা কী কাজে "
            "লাগবে জানান, যেমন: *৪০ হাজারের মধ্যে ভালো ক্যামেরার ফোন*।"
        ),
        "ambiguous": '"{subject}" নামে একাধিক মডেল আছে। কোনটি বোঝাতে চেয়েছেন?',
        "missing": (
            '"{subject}" মডেলটি আমার ক্যাটালগে পাইনি। মডেলের পুরো নাম লিখে আবার চেষ্টা করুন, '
            "অথবা বাজেট দিয়ে খুঁজতে বলুন।"
        ),
        "results_one": "আপনার চাহিদা অনুযায়ী সেরা অপশন:",
        "results": "আপনার চাহিদা অনুযায়ী সেরা {n}টি অপশন:",
        "results_hint": ("বাজেট, ব্র্যান্ড বা কী কাজে ব্যবহার করবেন জানালে আরও নির্দিষ্ট করে দিতে পারব।"),
        "near_intro": ("আপনার সব শর্ত মেনে কোনো পণ্য পাইনি। কাছাকাছি যেগুলো পেয়েছি (কিছু শর্ত পূরণ হয়নি):"),
        "near_hint": "বাজেট একটু বাড়ালে বা কিছু শর্ত কমালে আরও ভালো অপশন দেখাতে পারব।",
        "over_budget": "বাজেটের চেয়ে {amount} বেশি",
        "under_floor": "সর্বনিম্ন দামের চেয়ে {amount} কম",
        "ram_gap": "RAM {have}GB, আপনি চেয়েছেন কমপক্ষে {want}GB",
        "storage_gap": "স্টোরেজ {have}GB, আপনি চেয়েছেন কমপক্ষে {want}GB",
        "none": ("এই শর্তে কোনো পণ্য পাইনি। বাজেট একটু বাড়িয়ে বা কিছু শর্ত কমিয়ে আবার চেষ্টা করুন।"),
        "compare_title": "{a} বনাম {b}",
        "differences": "প্রধান পার্থক্য:",
        "cheaper": "{name} {diff} কম দামে পাওয়া যাচ্ছে।",
        "same_price": "দুটির দাম সমান।",
        "has": "{name}-এ {what} আছে ({high} বনাম {low})।",
        "spec_ram": "বেশি RAM",
        "spec_storage": "বেশি স্টোরেজ",
        "spec_camera": "বেশি মেগাপিক্সেলের মূল ক্যামেরা",
        "spec_battery": "বড় ব্যাটারি",
        "spec_display": "বড় ডিসপ্লে",
        "compare_hint": "কী কাজে ব্যবহার করবেন জানালে বলতে পারব কোনটি আপনার জন্য ভালো।",
        "lookup_title": "{name}-এর তথ্য:",
        "lookup_variants": ("এই মডেলের একাধিক কনফিগারেশন আছে, তাই দাম ও স্পেক আলাদা হতে পারে।"),
    },
}

# (text key, product attribute, number format) for the side-by-side comparison.
_COMPARED_SPECS = (
    ("spec_ram", "ram_gb", "{:g}GB"),
    ("spec_storage", "storage_gb", "{:g}GB"),
    ("spec_camera", "camera_mp", "{:g}MP"),
    ("spec_battery", "battery_mah", "{:g}mAh"),
    ("spec_display", "display_inch", '{:g}"'),
)


def render(plan: TurnPlan, language: str = "en") -> str:
    """The template reply for ``plan`` in "en" or "bn"."""
    text = TEXT.get(language, TEXT["en"])
    if plan.clarification is not None:
        return _clarification(plan, text)
    if plan.intent is Intent.OTHER:
        return text[_conversation_kind(plan.message)]
    if plan.comparison is not None:
        return _comparison(plan, text)
    if plan.intent is Intent.SPEC_LOOKUP and plan.products:
        return _lookup(plan, text)
    if plan.products:
        return _results(plan, text)
    if plan.near_misses:
        return _near_misses(plan, text)
    return text["none"]


def _conversation_kind(message: str) -> str:
    tokens = set(normalize_tokens(message))
    for kind in ("thanks", "bye", "help"):
        if kind in tokens:
            return kind
    return "hello"


def _clarification(plan: TurnPlan, text: dict[str, str]) -> str:
    c = plan.clarification
    assert c is not None
    if c.kind == AMBIGUOUS_PRODUCT:
        lines = [text["ambiguous"].format(subject=c.subject)]
        lines += [f"- **{p.name}** · {money(p.price_bdt)}" for p in c.options]
        return "\n".join(lines)
    if c.kind == MISSING_PRODUCT:
        return text["missing"].format(subject=c.subject)
    return text["unclear"]


def _results(plan: TurnPlan, text: dict[str, str]) -> str:
    title = text["results_one"] if len(plan.products) == 1 else text["results"]
    lines = [title.format(n=len(plan.products)), ""]
    lines += [_product_line(p) for p in plan.products]
    lines += ["", text["results_hint"]]
    return "\n".join(lines)


def _near_misses(plan: TurnPlan, text: dict[str, str]) -> str:
    lines = [text["near_intro"], ""]
    for product in plan.near_misses:
        reason = _gap_text(product, plan.constraints, text)
        lines.append(f"{_product_line(product)}" + (f" — *{reason}*" if reason else ""))
    lines += ["", text["near_hint"]]
    return "\n".join(lines)


def _comparison(plan: TurnPlan, text: dict[str, str]) -> str:
    a, b = plan.comparison  # type: ignore[misc]
    lines = [f"**{text['compare_title'].format(a=a.name, b=b.name)}**", ""]
    lines += [_product_line(a), _product_line(b), "", text["differences"]]
    lines += [f"- {d}" for d in _differences(a, b, text)]
    lines += ["", text["compare_hint"]]
    return "\n".join(lines)


def _lookup(plan: TurnPlan, text: dict[str, str]) -> str:
    first = plan.products[0]
    lines = [f"**{text['lookup_title'].format(name=first.name)}**", ""]
    for product in plan.products:
        specs = " · ".join([money(product.price_bdt), *key_specs(product)])
        suffix = f" ({product.shop})" if product.shop else ""
        lines.append(f"- {specs}{suffix}")
    if len(plan.products) > 1:
        lines += ["", text["lookup_variants"]]
    return "\n".join(lines)


def _differences(a: Product, b: Product, text: dict[str, str]) -> list[str]:
    if a.price_bdt == b.price_bdt:
        out = [text["same_price"]]
    else:
        cheaper, dearer = (a, b) if a.price_bdt < b.price_bdt else (b, a)
        diff = money(dearer.price_bdt - cheaper.price_bdt)
        out = [text["cheaper"].format(name=cheaper.name, diff=diff)]
    for key, attribute, fmt in _COMPARED_SPECS:
        value_a, value_b = getattr(a, attribute), getattr(b, attribute)
        if not (value_a and value_b) or value_a == value_b:
            continue  # nothing to compare, or no difference worth stating
        winner = a if value_a > value_b else b
        if attribute == "storage_gb" and "smartphone" in (a.category, b.category):
            fmt = "up to " + fmt  # phones list several storage options; this is the largest
        out.append(
            text["has"].format(
                name=winner.name,
                what=text[key],
                high=fmt.format(max(value_a, value_b)),
                low=fmt.format(min(value_a, value_b)),
            )
        )
    return out


def _product_line(product: Product) -> str:
    parts = [f"**{product.name}**", money(product.price_bdt), *key_specs(product)]
    line = "- " + " · ".join(parts)
    return f"{line} ({product.shop})" if product.shop else line


def _gap_text(product: Product, constraints: Constraints, text: dict[str, str]) -> str:
    gap = shortfall(product, constraints)
    parts = []
    if gap.over_budget:
        parts.append(text["over_budget"].format(amount=money(gap.over_budget)))
    if gap.under_floor:
        parts.append(text["under_floor"].format(amount=money(gap.under_floor)))
    if gap.ram:
        parts.append(text["ram_gap"].format(have=gap.ram[0], want=gap.ram[1]))
    if gap.storage:
        parts.append(text["storage_gap"].format(have=gap.storage[0], want=gap.storage[1]))
    return "; ".join(parts)
