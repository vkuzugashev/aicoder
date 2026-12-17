"""
Тесты RAG-хранилища: нарезка длинных записей при сохранении и честные пометки
обрезки при выдаче.

Главный регресс: `add_message` писал `content[:2000]`, `add_decision` —
`text[:1000]`: всё, что ниже лимита (итог теста, вывод diff, хвост диалога),
в память не попадало вообще и молча терялось. В поиске та же проблема была
невидимой: `page_content[:300]` без пометки читается моделью как полный ответ.

Запуск:  py -m pytest tests/test_rag_store.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from mycoder.stores.rag_store import RAGStore


# ===== Фейковое хранилище (Chroma/sentence-transformers не нужны) =====

class _FakeVectorStore:
    def __init__(self):
        self.saved = []          # [(doc, id)]

    def add_documents(self, docs, ids=None):
        ids = ids or [str(i) for i in range(len(self.saved), len(self.saved) + len(docs))]
        self.saved.extend(zip(docs, ids))

    def get(self, ids=None):
        have = {i for _, i in self.saved}
        return {"ids": [i for i in (ids or []) if i in have]}

    def similarity_search(self, query, k=5, filter=None):
        return [d for d, _ in self.saved[:k]]


def _store():
    st = RAGStore()
    st._initialized = True
    st.memory_store = _FakeVectorStore()
    st.code_store = _FakeVectorStore()
    return st


# ===== Вспомогательные функции =====

def test_chunk_text_keeps_everything():
    text = "\n".join(f"строка {i} " + "x" * 40 for i in range(200))
    pieces = RAGStore._chunk_text(text, 500)
    assert len(pieces) > 1
    assert all(len(p) <= 500 for p in pieces)
    joined = "\n".join(pieces)
    for probe in ("строка 0", "строка 99", "строка 199"):
        assert probe in joined, probe          # ни один фрагмент не потерян


def test_chunk_text_splits_single_huge_line():
    line = "y" * 4000
    pieces = RAGStore._chunk_text(line, 1000)
    assert len(pieces) == 4
    assert "".join(pieces) == line


def test_chunk_text_short_and_empty():
    assert RAGStore._chunk_text("короткий текст", 2000) == ["короткий текст"]
    assert RAGStore._chunk_text("   \n", 2000) == []


def test_excerpt_marks_truncation_with_missing_size():
    out = RAGStore._excerpt("a" * 1000, 300)
    assert "обрезано" in out and "700" in out
    assert RAGStore._excerpt("коротко", 300) == "коротко"


def test_part_note_only_for_multi_chunk():
    assert RAGStore._part_note({"chunk": 1, "chunks": 1}) == ""
    assert RAGStore._part_note({"chunk": 2, "chunks": 5}) == " [часть 2/5]"
    assert RAGStore._part_note({}) == ""


# ===== Сохранение =====

def test_add_message_keeps_tail_beyond_2000_chars():
    """Хвост длинного сообщения обязан попасть в память, а не отрезаться."""
    st = _store()
    tail = "ИТОГ: тесты упали, 7 failed"
    content = ("строка\n" * 700) + tail          # ~4900 символов
    st.add_message(HumanMessage(content=content))

    saved = st.memory_store.saved
    assert len(saved) > 1, "длинное сообщение режется на части"
    assert all(len(d.page_content) <= 2000 for d, _ in saved)
    assert any(tail in d.page_content for d, _ in saved), "хвост потерян"
    assert {d.metadata["chunks"] for d, _ in saved} == {len(saved)}
    assert len({i for _, i in saved}) == len(saved), "id частей уникальны"
    assert len({d.metadata["group"] for d, _ in saved}) == 1


def test_add_message_dedup_same_content():
    st = _store()
    content = "z" * 5000
    st.add_message(AIMessage(content=content))
    first = len(st.memory_store.saved)
    st.add_message(AIMessage(content=content))
    assert len(st.memory_store.saved) == first, "повтор того же сообщения не дублируется"


def test_add_message_short_stays_single_doc():
    st = _store()
    st.add_message(HumanMessage(content="Сделай мне нормальный README"))
    assert len(st.memory_store.saved) == 1
    doc, _ = st.memory_store.saved[0]
    assert doc.metadata["chunks"] == 1


def test_add_decision_keeps_tail_and_marker():
    st = _store()
    tail = "выбран вариант B, потому что X"
    text = "решение: " + ("контекст " * 400) + tail
    st.add_decision(text)
    saved = st.memory_store.saved
    assert len(saved) > 1
    assert saved[0][0].page_content.startswith("[DECISION]")
    assert any(tail in d.page_content for d, _ in saved), "хвост решения потерян"
    n = len(saved)
    st.add_decision(text)
    assert len(st.memory_store.saved) == n, "повтор решения не дублируется"


# ===== Выдача =====

def test_search_memory_shows_role_date_and_truncation():
    st = _store()
    st.memory_store.saved.append((Document(
        page_content="q" * 900,
        metadata={"role": "user", "timestamp": 1_700_000_000, "chunk": 1, "chunks": 2},
    ), "x1"))
    out = st.search_memory("q", k=1)
    assert out.startswith("[USER] "), out[:40]
    assert "[часть 1/2]" in out
    assert "обрезано" in out


def test_search_code_shows_source_and_truncation():
    st = _store()
    st.code_store.saved.append((Document(
        page_content="def f():\n" + "    pass\n" * 200,
        metadata={"source": "src/app.py", "chunk": 2, "chunks": 3},
    ), "c1"))
    out = st.search_code("f", k=1)
    assert "[FILE] src/app.py [часть 2/3]" in out, out[:80]
    assert "обрезано" in out


def test_get_recent_context_labels_history_and_code():
    st = _store()
    st.code_store.saved.append((Document(page_content="code " * 200,
                                         metadata={"source": "a.py"}), "k1"))
    st.memory_store.saved.append((Document(page_content="hist " * 200,
                                           metadata={"role": "assistant"}), "m1"))
    out = st.get_recent_context("q")
    assert "[CODE]" in out and "a.py" in out
    assert "[HISTORY]" in out and "[assistant]" in out
    assert out.count("обрезано") >= 2

