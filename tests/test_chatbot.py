import pytest

from techbot.chatbot import TEMPLATE_BACKEND, Chatbot
from techbot.generation.fallback import render
from techbot.generation.llm import LLMError
from techbot.models import Intent
from techbot.settings import load_settings


class FakeLLM:
    """A scripted stand-in for LLMClient."""

    label = "fake:model"

    def __init__(self, chunks=(), error=None, error_after=None):
        self.chunks = list(chunks)
        self.error = error
        self.error_after = error_after
        self.calls: list[list[dict]] = []
        self.checked = False

    def stream(self, messages):
        self.calls.append(messages)
        for i, chunk in enumerate(self.chunks):
            if self.error and self.error_after == i:
                raise self.error
            yield chunk
        if self.error and self.error_after is None:
            raise self.error
        if self.error and self.error_after is not None and self.error_after >= len(self.chunks):
            raise self.error

    def check(self):
        self.checked = True


@pytest.fixture
def make_bot(catalog, encoder):
    def build(llm=None):
        return Chatbot(catalog, encoder, llm)

    return build


def grounded_text(bot, message):
    """A reply that quotes real data for the products this message retrieves."""
    products = bot.pipeline.plan(message).products
    first = products[0]
    return f"Top pick: {first.name} at ৳{first.price_bdt:,}. It fits what you asked for."


class TestTemplateMode:
    def test_no_llm_means_template_replies(self, make_bot):
        reply = make_bot().ask("best camera phone under 40k")
        result = reply.collect()
        assert result.backend == TEMPLATE_BACKEND
        assert result.grounded
        assert "Here are the 5 best options" in result.response
        assert result.intent is Intent.SEARCH
        assert len(result.products) == 5

    def test_streaming_and_text_agree(self, make_bot):
        reply = make_bot().ask("laptop under 60k")
        streamed = "".join(reply)
        assert streamed == reply.text and reply.done and not reply.replaced

    def test_a_reply_can_only_be_iterated_once(self, make_bot):
        reply = make_bot().ask("laptop under 60k")
        list(reply)
        with pytest.raises(RuntimeError, match="only be iterated once"):
            list(reply)

    def test_state_flows_into_the_next_turn(self, make_bot):
        bot = make_bot()
        first = bot.ask("Samsung phone under 60k")
        first.collect()
        second = bot.ask("what about Apple?", state=first.state)
        second.collect()
        assert second.plan.constraints.brand == "Apple"
        assert second.plan.constraints.price_max == 60_000

    def test_bangla_in_gives_bangla_out(self, make_bot):
        result = make_bot().ask("৬০ হাজারের মধ্যে ল্যাপটপ").collect()
        assert "অপশন" in result.response

    def test_language_can_be_forced(self, make_bot):
        result = make_bot().ask("laptop under 60k", language="bn").collect()
        assert "অপশন" in result.response


class TestWithAnLlm:
    def test_a_grounded_reply_is_used_as_written(self, make_bot):
        probe = make_bot()
        text = grounded_text(probe, "best camera phone under 40k")
        llm = FakeLLM([text[:20], text[20:]])
        reply = make_bot(llm).ask("best camera phone under 40k")
        assert list(reply) == [text[:20], text[20:]]  # streamed as it arrived
        assert reply.text == text
        assert reply.backend == "fake:model"
        assert reply.grounded and not reply.replaced and reply.llm_error is None

    def test_the_prompt_carries_history_language_and_catalog_data(self, make_bot):
        probe = make_bot()
        llm = FakeLLM([grounded_text(probe, "৬০ হাজারের মধ্যে ল্যাপটপ")])
        history = [("user", "hi"), ("assistant", "hello")]
        make_bot(llm).ask("৬০ হাজারের মধ্যে ল্যাপটপ", history=history).collect()
        messages = llm.calls[0]
        assert "Reply in Bangla" in messages[0]["content"]
        assert [m["content"] for m in messages[1:3]] == ["hi", "hello"]
        assert "PRODUCTS (best match first):" in messages[-1]["content"]

    def test_an_invented_price_is_replaced_by_the_template(self, make_bot):
        llm = FakeLLM(["The best phone is a real bargain at only ৳9,999 today, buy it now."])
        reply = make_bot(llm).ask("best camera phone under 40k")
        assert "".join(reply).startswith("The best phone")  # the user saw it stream...
        assert reply.replaced  # ...so the UI must swap in the final text
        assert not reply.grounded
        assert reply.backend == TEMPLATE_BACKEND
        assert reply.text == render(reply.plan, "en")
        assert "9,999" not in reply.text
        result = reply.result
        assert any("grounding check" in n and "9,999" in n for n in result.notes)

    def test_a_product_that_was_not_supplied_is_replaced(self, make_bot):
        probe = make_bot()
        plan = probe.pipeline.plan("best camera phone under 40k")
        supplied = {p.name for p in plan.products}
        other = next(n for n in probe._names if n.startswith("samsung galaxy s2"))
        assert other not in {s.lower() for s in supplied}
        llm = FakeLLM([f"You should look at the {other} because it is popular and well reviewed."])
        reply = make_bot(llm).ask("best camera phone under 40k")
        reply.collect()
        assert not reply.grounded and reply.replaced

    def test_an_llm_failure_before_any_text_falls_back_quietly(self, make_bot):
        error = LLMError("model_not_found", "The model 'x' was not found.")
        reply = make_bot(FakeLLM(error=error)).ask("best camera phone under 40k")
        streamed = "".join(reply)
        assert streamed == reply.text and not reply.replaced
        assert reply.backend == TEMPLATE_BACKEND
        assert reply.llm_error is error
        assert reply.grounded
        assert any("LLM unavailable (model_not_found)" in n for n in reply.result.notes)

    def test_an_llm_failure_mid_stream_replaces_the_partial_text(self, make_bot):
        error = LLMError("timeout", "slow")
        reply = make_bot(FakeLLM(["Here are ", "some phones"], error=error, error_after=1)).ask(
            "best camera phone under 40k"
        )
        assert "".join(reply) == "Here are "
        assert reply.replaced and reply.text == render(reply.plan, "en")

    def test_replies_that_need_no_llm_never_call_it(self, make_bot):
        llm = FakeLLM(["should never be used by these turns"])
        bot = make_bot(llm)
        for message in (
            "hello",
            "thanks",
            "what can you do",
            "what is the weather",
            "iPhone 15 vs Galaxy S25 FE",  # model not in the catalog
            "iphone vs Galaxy S25 FE",  # which iPhone?
            "dell phone",  # nothing to show
        ):
            result = bot.ask(message).collect()
            assert result.backend == TEMPLATE_BACKEND, message
            assert result.response.strip(), message
        assert llm.calls == []

    def test_comparisons_lookups_and_near_misses_do_use_the_llm(self, make_bot):
        probe = make_bot()
        for message in (
            "Galaxy S25 FE vs iPhone 17e",
            "iPhone 17e price",
            "gaming laptop under 60k",
        ):
            plan = probe.pipeline.plan(message)
            first = (plan.products or plan.near_misses)[0]
            llm = FakeLLM([f"{first.name} is listed at ৳{first.price_bdt:,} and is worth a look."])
            reply = make_bot(llm).ask(message)
            reply.collect()
            assert reply.backend == "fake:model", message
            assert len(llm.calls) == 1, message


class TestConstruction:
    def test_from_settings_without_an_llm(self, catalog, encoder):
        bot = Chatbot.from_settings(catalog, encoder, load_settings({"LLM_BACKEND": "none"}))
        assert bot.llm is None and bot.llm_problem is None
        assert bot.backend_label == TEMPLATE_BACKEND

    def test_a_bad_llm_configuration_degrades_to_templates(self, catalog, encoder):
        bot = Chatbot.from_settings(catalog, encoder, load_settings({"LLM_BACKEND": "groq"}))
        assert bot.llm is None
        assert bot.llm_problem.kind == "config"
        assert bot.ask("laptop under 60k").collect().response

    def test_from_settings_with_a_key_builds_the_client(self, catalog, encoder):
        settings = load_settings({"GROQ_API_KEY": "k", "GROQ_MODEL": "a/b"})
        bot = Chatbot.from_settings(catalog, encoder, settings)
        assert bot.backend_label == "groq:a/b"

    def test_check_llm_delegates(self, make_bot):
        llm = FakeLLM()
        make_bot(llm).check_llm()
        assert llm.checked
        make_bot().check_llm()  # no LLM: nothing to check, no error
