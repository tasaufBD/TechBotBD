"""Vocabulary for query normalization and constraint extraction.

This module is data only. ``normalize.py`` turns it into lookup tables.

How the tables are used
-----------------------
``CONCEPTS`` maps a canonical English token to every spelling that should collapse onto
it: English synonyms, Banglish (romanized Bangla) spellings and Bengali words. The
catalog text is English, so normalizing queries towards English tokens also gives the
embedding model something close to the language of the documents.

Bengali entries are *stems*. The normalizer also accepts common inflections, so
listing ``ফোন`` covers ``ফোনের`` and ``ফোনটা`` as well.

Multi-word spellings are written with spaces and matched longest-first, so
``"কম দাম"`` ("low price") wins over the single word ``"কম"`` ("less").
"""

from __future__ import annotations

# fmt: off

# ---------------------------------------------------------------------------
# Concepts
# ---------------------------------------------------------------------------

CONCEPTS: dict[str, tuple[str, ...]] = {
    # --- product categories
    "phone": (
        "phone", "phones", "smartphone", "smartphones", "smart phone", "mobile",
        "mobiles", "mobile phone", "fon",
        "ফোন", "মোবাইল", "স্মার্টফোন", "স্মার্ট ফোন", "মোবাইল ফোন",
    ),
    "laptop": (
        "laptop", "laptops", "notebook", "notebooks",
        "ল্যাপটপ", "লেপটপ", "নোটবুক",
    ),
    # --- specs
    "camera": ("camera", "cameras", "cam", "photography", "ক্যামেরা", "ফটোগ্রাফি"),
    "battery": ("battery", "batteries", "backup", "ব্যাটারি", "ব্যাটারী", "ব্যাকআপ"),
    "ram": ("ram", "memory", "র্যাম", "র‍্যাম"),
    "storage": ("storage", "rom", "স্টোরেজ"),
    "processor": ("processor", "chipset", "cpu", "প্রসেসর", "চিপসেট", "সিপিইউ"),
    "display": ("display", "screen", "ডিসপ্লে", "স্ক্রিন", "স্ক্রীন"),
    "ssd": ("ssd", "এসএসডি"),
    "hdd": ("hdd", "এইচডিডি"),
    "gb": ("gb", "জিবি"),
    "tb": ("tb", "টিবি"),
    # --- use cases
    "gaming": ("gaming", "gamer", "gamers", "game", "games", "গেমিং", "গেমার", "গেম"),
    "student": (
        "student", "students", "শিক্ষার্থী", "ছাত্র", "ছাত্রী", "স্টুডেন্ট",
        "পড়াশোনা", "পড়ালেখা",
    ),
    "office": ("office", "অফিস"),
    "lightweight": (
        "lightweight", "light weight", "ultrabook", "ultraportable", "portable",
        "হালকা", "হালকা ওজন",
    ),
    "flagship": ("flagship", "ফ্ল্যাগশিপ", "ফ্ল্যাগশীপ"),
    "budget": ("budget", "বাজেট"),
    # --- price
    "cheap": (
        "cheap", "cheapest", "low price", "low budget", "sasta",
        "সস্তা", "সবচেয়ে সস্তা", "কম দাম", "কমদামী", "সবচেয়ে কম দাম",
    ),
    "price": ("price", "prices", "daam", "dam", "cost", "দাম", "মূল্য"),
    "tk": ("tk", "taka", "takar", "takay", "bdt", "৳", "টাকা"),
    "thousand": ("thousand", "hajar", "hazar", "hajaar", "হাজার"),
    "lakh": ("lakh", "lakhs", "lac", "lacs", "লাখ", "লক্ষ"),
    # --- price direction cues
    "under": (
        "under", "below", "within", "upto", "up to", "maximum", "at most",
        "less", "less than", "cheaper than", "not more than", "no more than",
        "moddhe", "modhye", "moddhey", "modhe", "niche", "porjonto", "kom",
        "মধ্যে", "নিচে", "নীচে", "পর্যন্ত", "কম", "চেয়ে কম", "এর চেয়ে কম",
    ),
    "above": (
        "above", "over", "more", "more than", "minimum", "at least", "upore",
        "opore", "beshi", "উপরে", "ওপরে", "বেশি", "চেয়ে বেশি", "এর চেয়ে বেশি",
    ),
    "around": ("around", "about", "approx", "approximately", "roughly", "prai", "প্রায়"),
    "to": ("to", "theke", "থেকে"),
    "and": ("and", "&", "ebong", "এবং", "ও"),
    "between": ("between",),
    # --- comparison
    "vs": ("vs", "versus", "banam", "bonam", "naki", "বনাম", "নাকি", "better than", "এর চেয়ে"),
    "compare": (
        "compare", "comparison", "comparing", "tulona", "tulna", "তুলনা", "তুলনামূলক",
    ),
    "difference": ("difference", "differences", "পার্থক্য"),
    # --- evaluation words
    "best": ("best", "sero", "sera", "shera", "সেরা", "সবচেয়ে ভালো", "সবচাইতে ভালো"),
    "good": ("good", "valo", "bhalo", "ভালো", "ভাল"),
    # --- question words
    "how much": ("koto", "কত", "কতো"),
    "what": ("ki", "কি", "কী"),
    "how": ("kemon", "kivabe", "কেমন", "কিভাবে", "কীভাবে"),
    "which": ("konta", "kon", "kontar", "কোন", "কোনটা", "কোনটি"),
    "where": ("kothay", "কোথায়"),
    "for": ("jonno", "জন্য"),
    # --- conversation
    "hello": (
        "hello", "hi", "hey", "assalamualaikum", "assalamu alaikum", "salam",
        "হ্যালো", "হাই", "সালাম", "আসসালামু আলাইকুম", "আসসালামুয়ালাইকুম",
    ),
    "thanks": ("thanks", "thank you", "thankyou", "thx", "ধন্যবাদ", "থ্যাংকস"),
    "bye": ("bye", "goodbye", "বিদায়", "আল্লাহ হাফেজ", "খোদা হাফেজ"),
    "help": ("help", "who are you", "what can you do", "how do you work", "সাহায্য"),
}

# Words that carry no signal for retrieval. They are removed during normalization.
DROPPED: tuple[str, ...] = (
    "er", "এর", "dao", "dekhao", "dekhan", "dekhaw", "den", "chai", "lagbe", "bolo",
    "bolun", "ekta", "wala", "wali", "plz", "pls", "der", "amar", "ami", "আমার", "আমি",
    "দাও", "দেখাও", "দেখান", "দিন", "দেন", "চাই", "লাগবে", "চাচ্ছি", "চাইছি",
    "বলো", "বলুন", "একটা", "একটি", "ওয়ালা",
)

# Common Bengali suffixes (case markers, articles, plurals) that may follow a stem.
BENGALI_SUFFIXES: tuple[str, ...] = (
    "র", "ের", "এর", "য়ের", "য়", "তে", "কে", "টা", "টি", "টার", "টির", "টাকে",
    "গুলো", "গুলি", "গুলোর", "গুলির", "গুলোতে", "খানা", "রা", "দের", "ে", "য়ে",
)

# Number-plus-unit tokens that are split apart, e.g. "60k" -> "60", "k".
SPLIT_UNITS = frozenset({
    "k", "lakh", "lakhs", "lac", "lacs", "hajar", "hazar", "thousand", "tk", "taka",
    "bdt", "gb", "tb", "mb", "mah", "mp", "inch", "hz", "w", "wh", "kg", "ghz",
})

# ---------------------------------------------------------------------------
# Brands
# ---------------------------------------------------------------------------

# Canonical brand names. Matching is case-insensitive; this casing is what the
# catalog filter and the UI use.
BRANDS: tuple[str, ...] = (
    "Samsung", "Apple", "Vivo", "Realme", "Oppo", "Xiaomi", "Motorola", "Tecno",
    "Infinix", "iQOO", "Google", "ZTE", "OnePlus", "Honor", "Huawei", "Nothing",
    "Itel", "Nokia", "Sony", "Walton", "Symphony", "Lenovo", "Asus", "Acer", "HP",
    "MSI", "Dell", "Gigabyte", "Microsoft", "Razer", "LG", "Chuwi",
)

# Product lines that identify a brand, and sometimes a category, on their own.
# alias -> (brand, category or None when the line spans phones and laptops)
MODEL_LINES: dict[str, tuple[str, str | None]] = {
    "iphone": ("Apple", "smartphone"),
    "macbook": ("Apple", "laptop"),
    "galaxy": ("Samsung", None),
    "pixel": ("Google", "smartphone"),
    "redmi": ("Xiaomi", None),
    "poco": ("Xiaomi", "smartphone"),
    "thinkpad": ("Lenovo", "laptop"),
    "ideapad": ("Lenovo", "laptop"),
    "legion": ("Lenovo", "laptop"),
    "loq": ("Lenovo", "laptop"),
    "vivobook": ("Asus", "laptop"),
    "zenbook": ("Asus", "laptop"),
    "rog": ("Asus", None),
    "aspire": ("Acer", "laptop"),
    "predator": ("Acer", "laptop"),
    "nitro": ("Acer", "laptop"),
    "pavilion": ("HP", "laptop"),
    "omen": ("HP", "laptop"),
    "victus": ("HP", "laptop"),
    "envy": ("HP", "laptop"),
    "inspiron": ("Dell", "laptop"),
    "xps": ("Dell", "laptop"),
    "latitude": ("Dell", "laptop"),
    "alienware": ("Dell", "laptop"),
    "surface": ("Microsoft", None),
}

# Bengali spellings of brands and product lines, keyed by the lowercase English token
# they normalize to.
BENGALI_BRAND_SPELLINGS: dict[str, tuple[str, ...]] = {
    "samsung": ("স্যামসাং", "স্যামসাঙ", "সামসাং"),
    "apple": ("অ্যাপল", "এপল"),
    "vivo": ("ভিভো",),
    "realme": ("রিয়েলমি", "রিয়েলমী"),
    "oppo": ("অপো", "ওপো", "অপ্পো"),
    "xiaomi": ("শাওমি", "শিয়াওমি", "জিয়াওমি"),
    "motorola": ("মটোরোলা", "মোটোরোলা"),
    "tecno": ("টেকনো",),
    "infinix": ("ইনফিনিক্স",),
    "google": ("গুগল",),
    "oneplus": ("ওয়ানপ্লাস", "one plus"),
    "huawei": ("হুয়াওয়ে",),
    "nothing": ("নাথিং",),
    "nokia": ("নকিয়া",),
    "walton": ("ওয়ালটন",),
    "symphony": ("সিম্ফনি",),
    "lenovo": ("লেনোভো", "লেনেভো"),
    "asus": ("আসুস",),
    "acer": ("এসার", "এইসার"),
    "hp": ("এইচপি",),
    "msi": ("এমএসআই",),
    "dell": ("ডেল",),
    "microsoft": ("মাইক্রোসফট",),
    "razer": ("রেজার",),
    "lg": ("এলজি",),
    "iphone": ("আইফোন",),
    "macbook": ("ম্যাকবুক",),
    "galaxy": ("গ্যালাক্সি",),
    "redmi": ("রেডমি",),
    "poco": ("পোকো",),
    "pixel": ("পিক্সেল",),
    "thinkpad": ("থিংকপ্যাড",),
    "ideapad": ("আইডিয়াপ্যাড",),
}

# Brand words that are also ordinary English. They only count as a brand when the
# next token confirms it ("nothing phone 2a", "honor 400"), so "nothing too
# expensive" does not filter on the brand Nothing.
AMBIGUOUS_BRANDS = frozenset({"nothing", "honor"})
AMBIGUOUS_BRAND_FOLLOWERS = frozenset({"phone", "cmf"})

# ---------------------------------------------------------------------------
# Price parsing
# ---------------------------------------------------------------------------

MULTIPLIERS = {"k": 1_000, "thousand": 1_000, "lakh": 100_000}
CURRENCY = frozenset({"tk"})

# A number followed by one of these is a spec, not a price ("16 gb", "5000 mah").
SPEC_UNITS = frozenset({"gb", "tb", "mb", "mah", "mp", "inch", "hz", "w", "wh", "kg", "ghz"})

# A number right after one of these is a model or chip number ("rtx 4060").
MODEL_NUMBER_PREFIXES = (
    frozenset({
        "rtx", "gtx", "rx", "gt", "mx", "arc", "radeon", "geforce", "quadro", "iris",
        "xe", "ultra", "core", "ryzen", "athlon", "celeron", "pentium", "snapdragon",
        "dimensity", "helio", "exynos", "kirin", "tensor", "vostro", "galaxy",
    })
    | frozenset(MODEL_LINES)
    | frozenset(b.lower() for b in BRANDS)
)

CEILING_CUES = frozenset({"under", "budget"})
FLOOR_CUES = frozenset({"above"})
APPROX_CUES = frozenset({"around"})

MIN_PRICE = 5_000  # smallest amount treated as a price
MAX_PRICE = 10_000_000
BARE_NUMBER_MIN = 10_000  # a bare number with no unit, currency or cue must be at least this
APPROX_SPREAD = 0.15  # "around 60k" means 60k plus or minus 15%

# ---------------------------------------------------------------------------
# Spec priorities and use cases
# ---------------------------------------------------------------------------

PRIORITY_CONCEPTS = ("camera", "battery", "ram", "display", "storage")
USE_CASE_CONCEPTS = ("gaming", "student", "office", "lightweight", "flagship")
SPEC_QUESTION_CONCEPTS = frozenset(
    {"battery", "camera", "ram", "storage", "display", "processor", "price"}
)
SOCIAL_CONCEPTS = frozenset({"hello", "thanks", "bye", "help"})

# ---------------------------------------------------------------------------
# Topic detection and follow-ups
# ---------------------------------------------------------------------------

# Words that show a message is about gadgets even when no filter could be extracted
# ("something for video editing"). Without any of these, and without a brand, spec or
# use case, a message is treated as off-topic instead of returning random products.
TOPIC_TERMS = frozenset({
    "editing", "programming", "coding", "video", "design", "designer", "browsing",
    "streaming", "travel", "kids", "developer", "engineering", "architecture",
    "rendering", "cad", "study", "work", "business", "photo", "selfie", "performance",
    "fast", "speed", "slim", "thin", "touchscreen", "touch", "oled", "amoled",
    "charging", "5g", "fingerprint", "waterproof", "dual", "sim", "heavy", "premium",
    "device", "gadget", "gadgets", "latest",
    "new", "reliable", "durable", "powerful", "smooth", "lag",
})

# Words that ask for more or different results from the same search.
FOLLOW_UP_TERMS = frozenset({
    "more", "another", "other", "others", "else", "alternative", "alternatives",
    "similar", "next", "আরও", "আরো", "অন্য", "অন্যগুলো",
})
