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

# Разбор структуры требует нативных грамматик. Без пакета карта живёт на
# фолбэке LANG_BY_EXT (язык/обход/кэш — это тестируется всегда), а AST-проверки
# пропускаются явно, а не падают с KeyError: падение без пакета маскирует
# настоящие регрессы разбора.
try:
    import tree_sitter_language_pack  # noqa: F401
    _HAS_PACK = True
except Exception:
    _HAS_PACK = False

requires_pack = pytest.mark.skipif(
    not _HAS_PACK,
    reason="нужен tree-sitter-language_pack: проверка реального разбора AST",
)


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


@requires_pack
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


@requires_pack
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

@requires_pack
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


@requires_pack
def test_builtin_calls_filtered(tmp_path):
    """print/len не попадают в граф вызовов."""
    p = _write(tmp_path, "m.py", "def f(xs):\n    print(len(xs))\n")
    e = rm.extract_file(p, "m.py", with_calls=True)
    assert "print" not in e["calls"]
    assert "len" not in e["calls"]


@requires_pack
def test_extract_calls_php_node_names(tmp_path):
    """PHP: вызовы ловятся реальными именами узлов (function_call_expression).

    Регресс: в _CALL_NODES стоял «function_call» — узла с таким именем в грамматике
    PHP нет, поэтому вызовы из .php не извлекались вообще.
    """
    p = _write(tmp_path, "m.php", "<?php\nfunction run_it() { helper(); $o->go(); }\n")
    e = rm.extract_file(p, "m.php", with_calls=True)
    assert e["lang"] == "php"
    assert "helper" in e["calls"], e["calls"]
    assert "go" in e["calls"], e["calls"]


@requires_pack
def test_extract_calls_counts_constructors(tmp_path):
    """Конструкторы — тоже вызовы: new Foo() даёт ребро на класс Foo."""
    p = _write(tmp_path, "app.js", "function make() { return new Widget(); }\n")
    e = rm.extract_file(p, "app.js", with_calls=True)
    assert "Widget" in e["calls"], e["calls"]


# ===== Фолбэк без пакета грамматик (регресс на мёртвый LANG_BY_EXT) =====
def test_detect_language_falls_back_to_extension_table(monkeypatch):
    """Без пакета язык берётся из LANG_BY_EXT: карта не пустеет молча.

    Регресс: `return LANG_BY_EXT.get(suffix)` стоял после `return names` внутри
    _extract_calls — недостижимый код, а detect_language без пакета возвращал
    None для всех файлов, обход давал 0 файлов, build() затирал кэш.
    """
    import mycoder.utils.repo_map as mod
    assert mod.LANG_BY_EXT  # таблица существует и используется
    for name, lang in (("a/b.py", "python"), ("x.cs", "csharp"), ("m.go", "go"),
                       ("i.ts", "typescript"), ("r.rs", "rust")):
        assert mod.detect_language(name) == lang, name
    # denylist сильнее фолбэка: документация в карту не идёт никогда
    assert mod.detect_language("README.md") is None
    assert mod.detect_language("notes.txt") is None
    assert mod.supported("a.py") is True


def test_build_keeps_nonempty_cache_when_walk_finds_nothing(tmp_path, monkeypatch):
    """Пустой обход не затирает ранее собранную карту."""
    cache = tmp_path / "cache.json"
    monkeypatch.setattr(rm.config, "REPO_MAP_CACHE", cache, raising=False)
    # Кэш «из прошлой жизни»: непустой
    cache.write_text('{"version": 1, "files": {"a.py": {"rel": "a.py", "lang": "python",'
                     ' "mtime": 1, "size": 1, "symbols": [], "imports": [], "calls": []}}}',
                     encoding="utf-8")
    empty_root = tmp_path / "empty"
    empty_root.mkdir()

    data = rm.build(empty_root, with_calls=False)

    assert "a.py" in data["files"], "пустой обход не должен стирать кэш"
    assert data["stats"]["wiped"] == 1
    # Сам файл кэша не перезаписан пустотой
    assert "a.py" in cache.read_text(encoding="utf-8")


def test_build_saves_when_files_present(tmp_path, monkeypatch):
    """Обычный путь: непустой результат пишется в кэш, wiped не ставится."""
    cache = tmp_path / "cache.json"
    monkeypatch.setattr(rm.config, "REPO_MAP_CACHE", cache, raising=False)
    root = tmp_path / "proj"
    _write(root, "a.py", "def a():\n    pass\n")

    data = rm.build(root, with_calls=False)

    assert "a.py" in data["files"]
    assert data["stats"]["wiped"] == 0
