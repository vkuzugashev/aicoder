# -*- coding: utf-8 -*-
"""Тесты update_state_section / init_project_state: oversized-раздел ОТКЛОНЯЕТСЯ
с конкретным таргетом (не пишется и не обрезается — смысл не теряется).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest

from mycoder.config import config
from mycoder.tools import state_tools as st_mod


@pytest.fixture
def _state_env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECT_STATE_FILE", tmp_path / "PROJECT_STATE.md", raising=False)
    monkeypatch.setattr(config, "PLAN_FILE", tmp_path / "active_plan.json", raising=False)
    monkeypatch.setattr(config, "STATE_MAX_BYTES", 400, raising=False)
    monkeypatch.setattr(config, "REPO_MAP_ENABLED", False, raising=False)
    return tmp_path


def test_update_state_section_rejects_oversized(_state_env):
    out = st_mod.init_project_state.invoke(
        {"goals": "короткие цели", "structure": "структура", "roadmap": ""})
    assert out.startswith("✅"), out
    before = config.PROJECT_STATE_FILE.read_text(encoding="utf-8")

    out2 = st_mod.update_state_section.invoke(
        {"section": "цели", "content": "x" * 5000})
    assert out2.startswith("❌"), out2
    assert "НЕ записан" in out2 and "Б" in out2, out2
    # файл не изменился: ничего не записано и не обрезано (смысл не теряется)
    assert config.PROJECT_STATE_FILE.read_text(encoding="utf-8") == before


def test_update_state_section_saves_within_limit(_state_env):
    st_mod.init_project_state.invoke({"goals": "g", "structure": "s", "roadmap": ""})
    out = st_mod.update_state_section.invoke(
        {"section": "цели", "content": "краткая сводка целей"})
    assert out.startswith("✅"), out
    assert "краткая сводка целей" in config.PROJECT_STATE_FILE.read_text(encoding="utf-8")


def test_update_state_section_can_shrink_after_reject(_state_env):
    st_mod.init_project_state.invoke({"goals": "g", "structure": "s", "roadmap": ""})
    big = st_mod.update_state_section.invoke({"section": "цели", "content": "y" * 5000})
    assert big.startswith("❌"), big
    ok = st_mod.update_state_section.invoke({"section": "цели", "content": "поскорее"})
    assert ok.startswith("✅"), ok
    assert "поскорее" in config.PROJECT_STATE_FILE.read_text(encoding="utf-8")


def test_update_state_section_unknown_section(_state_env):
    st_mod.init_project_state.invoke({"goals": "g", "structure": "s", "roadmap": ""})
    out = st_mod.update_state_section.invoke({"section": "нет", "content": "x"})
    assert out.startswith("❌"), out
