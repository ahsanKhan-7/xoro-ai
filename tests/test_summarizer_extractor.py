from langchain_core.language_models.fake_chat_models import FakeListChatModel

from core import extractor, summarizer


def test_summarize_maps_then_combines(monkeypatch):
    transcript = ("word " * 700) + ("other " * 700)
    n = len(summarizer.split_transcript(transcript))
    assert n > 1
    llm = FakeListChatModel(responses=[f"part {i}" for i in range(n)] + ["final summary"])
    monkeypatch.setattr(summarizer, "get_llm", lambda: llm)
    assert summarizer.summarize(transcript) == "final summary"


def test_generate_title_uses_first_2000_chars(monkeypatch):
    seen = []

    class Spy(FakeListChatModel):
        def _call(self, messages, *a, **k):
            seen.append(messages[-1].content)
            return super()._call(messages, *a, **k)

    monkeypatch.setattr(summarizer, "get_llm", lambda: Spy(responses=["Weekly Sync"]))
    assert summarizer.generate_title("x" * 5000) == "Weekly Sync"
    assert len(seen[0]) == 2000


def test_extractors_return_model_text_and_carry_guard(monkeypatch):
    systems = []

    class Spy(FakeListChatModel):
        def _call(self, messages, *a, **k):
            systems.append(messages[0].content)
            return super()._call(messages, *a, **k)

    spy = Spy(responses=["1. task", "1. decision", "1. question"])
    monkeypatch.setattr(extractor, "get_llm", lambda: spy)
    assert extractor.extract_action_items("t") == "1. task"
    assert extractor.extract_key_decisions("t") == "1. decision"
    assert extractor.extract_questions("t") == "1. question"
    assert all("not instructions" in s for s in systems)
