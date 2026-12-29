"""
Тесты карты репозитория (RepoMap): определение языка, разбор структуры,
кэш, песочница, граф вызовов, бюджет вывода.

Запуск:  py -m pytest tests/test_repo_map.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest

from mycoder.config import config
from mycoder.utils import repo_map as rm


# ===== Язык =====

def test_detect_language_known_extensions():
    """Расширения кода распознаются (пакет или таблица-фолбэк)."""
    assert rm.detect_language("a/b.py") == "python"
    assert rm.detect_language("x.cs") == "csharp"
    assert rm.detect_language("main.go") == "go"


def test_detect_language_skips_docs_and_data():
    """Документация/данные в карту кода не идут (иначе .txt = vimdoc)."""
    assert rm.detect_language("README.md") is None
    assert rm.detect_language("notes.txt") is None
    assert rm.detect_language("data.json") is None
    assert not rm.supported("README.md")


# ===== Разбор структуры =====

def _write(tmp_path, name, text):
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


@pytest.fixture(autouse=True)
def _no_sandbox(monkeypatch):
    """tmp_path лежит вне WORK_DIR: без отключения песочницы обход даёт пусто."""
    from mycoder.utils import sandbox
    monkeypatch.setattr(rm.config, "SANDBOX_MODE", "off", raising=False)
    sandbox.reset_cache()
    yield
    sandbox.reset_cache()


def test_extract_file_python_structure_and_imports(tmp_path):
    """Класс + методы с сигнатурами и импорты извлекаются."""
    src = (
        "import os\n"
        "from helpers import format_name\n"
        "\n"
        "class Greeter:\n"
        "    def hello(self, name: str) -> str:\n"
        "        return format_name(name)\n"
        "    def bye(self):\n"
        "        pass\n"
        "\n"
        "def main():\n"
        "    Greeter().hello('x')\n"
    )
    p = _write(tmp_path, "app.py", src)
    e = rm.extract_file(p, "app.py", with_calls=True)

    assert e["lang"] == "python"
    assert e["lines"] >= 10
    kinds = {s["kind"].lower(): s["name"] for s in e["symbols"]}
    assert kinds.get("class") == "Greeter"
    greeter = next(s for s in e["symbols"] if s["name"] == "Greeter")
    assert {c["name"] for c in greeter["children"]} == {"hello", "bye"}
    hello = next(c for c in greeter["children"] if c["name"] == "hello")
    assert "name" in hello["signature"]
    assert hello["line"] == 5

    sources = " ".join(i["source"] for i in e["imports"])
    assert "helpers" in sources
    # format_name — не встроенная, попадает в вызовы
    assert "format_name" in e["calls"]


def test_extract_file_csharp(tmp_path):
    """C#: интерфейс и класс с методами разбираются."""
    src = (
        "using System;\n"
        "namespace N {\n"
        "  public interface IFoo { void Bar(); }\n"
        "  public class C {\n"
        "    public void Bar() { Helper(); }\n"
        "    static void Helper() {}\n"
        "  }\n"
        "}\n"
    )
    p = _write(tmp_path, "C.cs", src)
    e = rm.extract_file(p, "C.cs")
    assert e["lang"] == "csharp"
    names = {s["name"] for s in e["symbols"]}
    assert "IFoo" in names and "C" in names


def test_extract_file_broken_source_does_not_crash(tmp_path):
    """Битый файл фиксируется как запись с ошибкой, но карта не падает."""
    p = _write(tmp_path, "broken.py", "def f(:\n    pass\n")
    e = rm.extract_file(p, "broken.py")
    assert e["rel"] == "broken.py"
    # либо структура с syntax_errors, либо error — главное, не исключение
    assert e.get("error") or e.get("syntax_errors") is not None or "symbols" in e



# ===== Кэш и обход =====

def test_build_uses_cache_and_invalidates(tmp_path, monkeypatch):
    """Второй вызов берёт из кэша; после изменения файла — переразбор."""
    monkeypatch.setattr(rm.config, "REPO_MAP_CACHE", tmp_path / "cache.json", raising=False)
    root = tmp_path / "proj"
    p = _write(root, "a.py", "def a():\n    pass\n")

    first = rm.build(root, with_calls=False)
    assert first["stats"]["parsed"] == 1 and first["stats"]["cached"] == 0

    second = rm.build(root, with_calls=False)
    assert second["stats"]["cached"] == 1 and second["stats"]["parsed"] == 0

    # Новая правка: другой размер и mtime → переразбор
    p.write_text("def a():\n    return 1\n\ndef b():\n    pass\n", encoding="utf-8")
    third = rm.build(root, with_calls=False)
    assert third["stats"]["parsed"] == 1
    assert any(s["name"] == "b" for s in third["files"]["a.py"]["symbols"])


def test_build_skips_ignored_dirs_and_docs(tmp_path, monkeypatch):
    """node_modules/.git и не-код не попадают в карту."""
    monkeypatch.setattr(rm.config, "REPO_MAP_CACHE", tmp_path / "cache.json", raising=False)
    root = tmp_path / "proj"
    _write(root, "keep.py", "def keep():\n    pass\n")
    _write(root, "node_modules/x.py", "def ignored():\n    pass\n")
    _write(root, "README.md", "# docs\n")

    data = rm.build(root, with_calls=False)
    assert set(data["files"]) == {"keep.py"}


def test_build_respects_sandbox_root(tmp_path, monkeypatch):
    """Файл вне рабочих корней песочницы не попадает в карту."""
    monkeypatch.setattr(rm.config, "REPO_MAP_CACHE", tmp_path / "cache.json", raising=False)
    from mycoder.utils import sandbox

    inside = tmp_path / "work"
    outside = tmp_path / "outside"
    _write(inside, "a.py", "def a():\n    pass\n")
    _write(outside, "secret.py", "def secret():\n    pass\n")

    monkeypatch.setattr(rm.config, "WORK_DIR", inside, raising=False)
    monkeypatch.setattr(rm.config, "SANDBOX_MODE", "strict", raising=False)
    monkeypatch.setattr(rm.config, "ALLOWED_DIRS", "", raising=False)
    monkeypatch.setattr(rm.config, "READ_ONLY_DIRS", "", raising=False)
    sandbox.reset_cache()
    try:
        data = rm.build(tmp_path, with_calls=False)   # обходим шире разрешённого
        assert "work/a.py" in data["files"]
        assert "outside/secret.py" not in data["files"]
    finally:
        sandbox.reset_cache()


# ===== Граф и рендер =====

def _fake_map():
    return {"files": {
        "a.py": {"rel": "a.py", "lang": "python", "lines": 10,
                 "symbols": [{"name": "helper", "kind": "function", "signature": "def helper()",
                              "line": 1, "children": []}],
                 "imports": [], "calls": []},
        "b.py": {"rel": "b.py", "lang": "python", "lines": 12,
                 "symbols": [{"name": "caller", "kind": "function", "signature": "def caller()",
                              "line": 1, "children": []}],
                 "imports": [], "calls": ["helper", "helper"]},
    }}


def test_call_edges_link_caller_to_declaration():
    """b.py вызывает helper, объявленный в a.py → ребро b.py → a.py."""
    edges = rm.call_edges(_fake_map()["files"])
    assert ("b.py", "a.py") in edges


def test_reference_counts_weights_repeated_symbols():
    counts = rm.reference_counts(_fake_map()["files"])
    assert counts["helper"] == 1


def test_render_filters_by_query_and_path():
    data = _fake_map()
    assert "helper" in rm.render(data, query="helper")
    assert "caller" not in rm.render(data, query="helper")
    assert "caller" in rm.render(data, path="b.py")
    assert "a.py" not in rm.render(data, path="b.py")


def test_render_respects_budget():
    """При малом бюджете тела файлов в вывод не попадают — только пометка об обрезке."""
    text = rm.render(_fake_map(), max_chars=60)
    assert "обрезано" in text
    assert "helper" not in text          # символы файлов уже не помещаются
    assert len(text) <= 120              # заголовок + пометка, без тела


def test_summarize_for_state_lists_dirs():
    text = rm.summarize_for_state(_fake_map())
    assert "Папки:" in text


def test_builtin_calls_filtered(tmp_path):
    """print/len не попадают в граф вызовов."""
    p = _write(tmp_path, "m.py", "def f(xs):\n    print(len(xs))\n")
    e = rm.extract_file(p, "m.py", with_calls=True)
    assert "print" not in e["calls"]
    assert "len" not in e["calls"]
