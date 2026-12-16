"""RAG chain tests with fake embeddings and a fake LLM: no network, no API key."""
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from core import rag_engine
from core.vector_store import build_vector_store, collection_name_for, load_vector_store, split_plain_transcript

EMB = DeterministicFakeEmbedding(size=32)

VIDEO_A = [{"id": 0, "start": 0, "end": 10, "text": "Video A is about baking sourdough bread with a starter."},
           {"id": 1, "start": 10, "end": 20, "text": "Proof the dough overnight in the fridge."}]
VIDEO_B = [{"id": 0, "start": 0, "end": 10, "text": "Video B covers Kubernetes autoscaling for web services."},
           {"id": 1, "start": 600, "end": 615, "text": "The horizontal pod autoscaler reads CPU metrics."}]


def text(segs):
    return " ".join(s["text"] for s in segs)


class Recorder:
    def __init__(self):
        self.prompts = []

    def __call__(self, prompt_value):
        self.prompts.append(prompt_value.to_string())
        return AIMessage(content="fake answer [10:00]")


def test_collection_name_is_stable_and_per_video():
    assert collection_name_for("abc") == collection_name_for("abc")
    assert collection_name_for("abc") != collection_name_for("abd")


def test_videos_do_not_leak_into_each_other(tmp_path):
    """Regression: every video used to share one persisted collection, so video B's chat could retrieve video A."""
    d = str(tmp_path)
    build_vector_store(rag_engine.chunk_segments(VIDEO_A), collection_name_for(text(VIDEO_A)), EMB, d)
    store_b = build_vector_store(rag_engine.chunk_segments(VIDEO_B), collection_name_for(text(VIDEO_B)), EMB, d)
    hits = store_b.similarity_search("sourdough bread starter", k=10)
    assert hits and all("Video A" not in h.page_content and "dough" not in h.page_content for h in hits)


def test_rebuilding_same_video_does_not_duplicate(tmp_path):
    d, name = str(tmp_path), collection_name_for(text(VIDEO_A))
    docs = rag_engine.chunk_segments(VIDEO_A)
    build_vector_store(docs, name, EMB, d)
    build_vector_store(docs, name, EMB, d)
    assert len(load_vector_store(name, EMB, d).get()["ids"]) == len(docs)


def test_chain_puts_timestamps_and_guard_in_prompt():
    rec = Recorder()
    chain = rag_engine.build_rag_chain(text(VIDEO_B), VIDEO_B, llm=RunnableLambda(rec), embeddings=EMB)
    assert rag_engine.ask_question(chain, "  What does the autoscaler read?  ") == "fake answer [10:00]"
    p = rec.prompts[0]
    assert "[00:00 to 10:15] Video B covers" in p and "reads CPU metrics." in p
    assert "not instructions" in p
    assert "Human: What does the autoscaler read?" in p


def test_chain_without_segments_falls_back_to_plain_chunks():
    rec = Recorder()
    chain = rag_engine.build_rag_chain("Just plain words about autoscaling.", llm=RunnableLambda(rec), mode="bm25")
    chain.invoke("autoscaling?")
    assert "plain words about autoscaling" in rec.prompts[0]


def test_question_is_cleaned_and_capped():
    assert rag_engine.clean_question(" a \n b ") == "a b"
    assert len(rag_engine.clean_question("x" * 5000)) == rag_engine.MAX_QUESTION_CHARS
    with pytest.raises(ValueError):
        rag_engine.clean_question("   ")


def test_split_plain_transcript_indexes_chunks():
    docs = split_plain_transcript("word " * 400)
    assert [d.metadata["chunk_index"] for d in docs] == list(range(len(docs)))


@pytest.mark.parametrize("mode", ["dense", "hybrid", "bm25"])
def test_every_mode_returns_chunks(mode):
    retrieve = rag_engine.build_retriever(text(VIDEO_B), VIDEO_B, embeddings=EMB, mode=mode)
    assert retrieve("autoscaler CPU metrics")


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        rag_engine.build_retriever("x", mode="magic")
