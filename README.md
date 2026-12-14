# TechBot BD

A gadget recommendation chatbot for Bangladesh that understands Bangla, Banglish
(romanized Bangla) and English. Ask for a phone or laptop the way you would ask a
shopkeeper, and it answers from a real product catalog instead of guessing.

The first version was a course project for NLP at AIUB, shown at Infinity AI Build
Fest 2026. This repository is a cleaned-up and extended rewrite of it, with tests, an
evaluation harness and documented design decisions.

## What it does

* Reads queries in Bangla, Banglish and English, including mixed ones such as
`60k er moddhe gaming laptop dao`.
* Extracts structured constraints from free text: price ceiling or range, brand,
category, sub-category (gaming, flagship, lightweight) and which spec matters most
(camera, battery, RAM, display, storage).
* Filters the catalog on those hard constraints first, then ranks what is left by
semantic similarity and the requested spec.
* Compares two named products, and answers direct spec questions about one product.
* Generates the reply with an LLM that only sees the retrieved products, then checks
that every price and product name in the reply actually exists in that context.
* Runs without any API key. With `LLM\_BACKEND=none` the reply is built from templates.
* Has a Shop Mode where a retailer uploads their own inventory CSV and chats against it.

## Quickstart

Requires Python 3.10 or newer.

```bash
git clone https://github.com/<your-username>/techbot-bd.git
cd techbot-bd

python -m venv .venv
# Windows:      .venv\\Scripts\\activate
# macOS/Linux:  source .venv/bin/activate

pip install -e .
streamlit run app/streamlit\_app.py
```

The first launch downloads the embedding model (about 120 MB). Later launches start in
a few seconds. Out of the box the app uses template replies. To use an LLM, copy
`.env.example` to `.env` and set `GROQ\_API\_KEY`, or point it at a local Ollama model
(see [LLM backends](#llm-backends)).

Command-line version:

```bash
techbot --lang en              # English replies
techbot --backend ollama       # use a local model
techbot --debug                # print parsed constraints and scores
```

## Example queries

|Query|What the system extracts|
|-|-|
|`৬০ হাজারের মধ্যে গেমিং ল্যাপটপ`|laptop, gaming sub-category, price up to ৳60,000|
|`60k er moddhe phone dekhao`|smartphone, price up to ৳60,000|
|`best camera phone under 40k`|smartphone, price up to ৳40,000, ranked by camera|
|`৫০ হাজার থেকে ৮০ হাজারের ল্যাপটপ`|laptop, price between ৳50,000 and ৳80,000|
|`সবচেয়ে সস্তা Apple ফোন`|brand Apple, smartphone, cheapest first|
|`Galaxy S25 FE vs iPhone 17e`|comparison of two resolved products|

Follow-ups inherit context ("Apple phones", then "something cheaper"), and the context
resets when you switch category or brand.

## How it works

```mermaid
flowchart LR
    Q\["User query"] --> N\["Normalize<br/>Unicode, Banglish lexicon"]
    N --> X\["Extract constraints<br/>price, brand, category, spec priority"]
    N --> I\["Classify intent"]
    X --> D{"Intent?"}
    I --> D
    D -->|SEARCH| F\["Filter catalog<br/>hard constraints"]
    F --> S\["Semantic re-rank<br/>E5 + FAISS, spec boost"]
    D -->|COMPARE / SPEC\_LOOKUP| C\["Resolve products<br/>fuzzy name match"]
    D -->|OTHER| O\["Canned reply<br/>no retrieval"]
    S --> P\["Grounded prompt"]
    C --> P
    P --> L\["LLM<br/>Groq, Ollama or template"]
    L --> G\["Grounding guard<br/>check prices and names"]
    G --> A\["Answer and product cards"]
    O --> A
```

A longer walkthrough is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Design decisions

**Filter first, rank second.** Embeddings are soft: for "laptop under 60k" the most
similar laptops are often premium ones, and filtering afterwards leaves nothing. So hard
constraints are applied exactly with pandas, and the embedding model only orders the
survivors.

**Rule-based NLP for constraints and intent.** The domain is narrow and there is no
labeled training data, so extraction and intent use a lexicon and rules. They are easy to
inspect and debug, and the evaluation harness measures where they fail. The `intent`
module has one entry point, so a learned classifier could replace it later.

**FAISS at small scale.** With a few hundred products, a plain NumPy dot product would
be fast enough. FAISS is kept behind a small index wrapper so the catalog can grow, for
example when a shop uploads thousands of rows.

**One client for every LLM.** Groq and Ollama both expose an OpenAI-compatible chat API,
so one client covers both. Model IDs live in configuration, because hosted model
catalogs change. The first version hard-coded a model that has since been retired.

**Grounding before trust.** The LLM is told to use only the supplied products, and the
guard verifies that it did. If the reply mentions a price or product that is not in the
retrieved set, it is replaced with a deterministic template reply.

## Configuration

All settings are environment variables, read from `.env` if present. See
[.env.example](.env.example).

|Variable|Default|Purpose|
|-|-|-|
|`LLM\_BACKEND`|`auto`|`auto`, `groq`, `ollama` or `none`|
|`GROQ\_API\_KEY`|empty|Required for `groq`|
|`GROQ\_MODEL`|`openai/gpt-oss-120b`|Groq model ID|
|`OLLAMA\_MODEL`|`gemma3:4b`|Local model name|
|`OLLAMA\_BASE\_URL`|`http://localhost:11434/v1`|Ollama's OpenAI-compatible endpoint|
|`LLM\_TEMPERATURE`|`0.3`|Sampling temperature|
|`LLM\_TIMEOUT\_SECONDS`|`60`|Per-request timeout|
|`EMBEDDING\_MODEL`|`intfloat/multilingual-e5-small`|Any sentence-transformers model|
|`PRODUCTS\_CSV`|`data/processed/products.csv`|Catalog used in General Mode|
|`LOG\_LEVEL`|`INFO`|Python logging level|

## LLM backends

* **`none`**: template replies. No key, no network. Good for trying the app and for tests.
* **`groq`**: hosted models through Groq's API. Set `GROQ\_API\_KEY`. Groq retires models
now and then; if you get a "model not found" error, pick a current ID from
[Groq's deprecation page](https://console.groq.com/docs/deprecations) and set
`GROQ\_MODEL`.
* **`ollama`**: install [Ollama](https://ollama.com), run `ollama pull gemma3:4b`, keep
`ollama serve` running. Small local models are weaker at Bangla, so expect plainer
replies than with a hosted model.
* **`auto`** (default): `groq` when a key is set, otherwise `none`.

## Data

The General Mode catalog has 413 products: 270 laptops from Ryans and 143 phones from
Dazzle, collected in May 2026.

* `data/raw/` holds the scraped files and `categories.xlsx`, which supplies the
gaming, flagship and lightweight sub-category labels.
* `data/processed/products.csv` is the cleaned catalog the app loads.
* `data/processed/cleaning\_report.md` records what the cleaning step changed.

To rebuild the catalog from the raw files:

```bash
pip install -e ".\[data]"
python scripts/build\_dataset.py
```

Please read these before reusing the data:

* It is a point-in-time snapshot, not live. Prices and availability will have changed.
* The `url` column points to each shop's category page, not to the individual product.
* Phone listings give several storage options in one field, so the scraped price may
not apply to every option listed.
* This project is not affiliated with Ryans or Dazzle. Product names and trademarks
belong to their owners. The data was collected for study and portfolio purposes; if
you are a rights holder and want it removed, please open an issue.
* The MIT license covers the code only, not the third-party product data.

## Shop Mode

Choose Shop Mode in the sidebar, enter the shop name and WhatsApp number, and upload
a CSV. Each recommendation then gets a pre-filled WhatsApp inquiry link.

Required columns: `name`, `category` (`laptop` or `smartphone`), `price\_bdt`.
Optional columns: `brand`, `processor`, `generation`, `ram\_gb`, `storage`, `gpu`,
`display\_inch`, `battery\_mah`, `camera\_mp`, `sub\_category`, `url`. A template CSV can be
downloaded from the sidebar.

## Limitations

* The catalog is small: 413 products from two shops, and no live prices.
* Rule-based extraction fails on phrasings the lexicon does not cover.
* Recommendations come from specs and price only. There are no user reviews, benchmarks
or stock information.
* Bangla quality depends on the LLM. Small local models are noticeably weaker.

## Project structure

```
techbot-bd/
├── app/
│   ├── streamlit\_app.py       # Streamlit UI
│   └── components.py          # product cards, sidebar, explainability panel
├── data/
│   ├── raw/                   # scraped CSVs and categories.xlsx
│   └── processed/             # products.csv, cleaning\_report.md
├── docs/
│   ├── ARCHITECTURE.md
│   └── EVALUATION.md
├── eval/
│   └── queries.jsonl          # labeled evaluation queries
├── scripts/
│   ├── build\_dataset.py       # raw -> processed catalog
│   └── run\_eval.py            # evaluation harness
├── src/techbot/
│   ├── settings.py            # configuration from environment
│   ├── models.py              # dataclasses: Product, Constraints, ChatResult
│   ├── catalog.py             # load and validate product data
│   ├── conversation.py        # follow-up context handling
│   ├── pipeline.py            # orchestrates one chat turn
│   ├── cli.py                 # command-line interface
│   ├── nlp/                   # normalize, lexicon, extract, intent
│   ├── retrieval/             # index, ranker, compare
│   └── generation/            # llm, prompts, guard, fallback
└── tests/
```

## AI assistance disclosure

I used AI assistance on this project and want that to be clear to anyone reading it.

* **This rewrite (v0.2).** Claude (Anthropic) audited the first version, proposed the
redesign, and drafted the code, tests, evaluation set in this repository.

## Acknowledgements

* [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) for
embeddings, loaded through [Sentence-Transformers](https://www.sbert.net/)
* [FAISS](https://github.com/facebookresearch/faiss) for vector search
* [Streamlit](https://streamlit.io/) for the UI
* [Groq](https://groq.com/) and [Ollama](https://ollama.com/) for LLM inference
* Ryans and Dazzle for the public product listings the catalog was built from

## License

Code: MIT, see [LICENSE](LICENSE). Product data in `data/` is a third-party snapshot and
is not covered by it.

