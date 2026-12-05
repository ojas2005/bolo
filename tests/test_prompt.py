from bolo.dialogue.prompt import SYSTEM_PROMPT, greeting, system_prompt
from bolo.dialogue.tools import _TOOLS


def test_prompt_is_static_and_names_the_shop() -> None:
    p = system_prompt("Sharma Kirana Store")
    assert p == system_prompt("Sharma Kirana Store")  # byte-stable, so it caches
    assert "Sharma Kirana Store" in p and "{" not in p


def test_prompt_states_the_speech_rules() -> None:
    for rule in ("under 15 words", "354 rupaye", "Never write Rs", "Roman script"):
        assert rule in SYSTEM_PROMPT


def test_prompt_only_names_tools_that_exist() -> None:
    import re

    named = set(re.findall(r"\b[a-z]+(?:_[a-z]+)+\b", SYSTEM_PROMPT))
    assert named <= set(_TOOLS), named - set(_TOOLS)
    assert {"search_catalog", "start_read_back", "accept_read_back", "confirm_order"} <= named


def test_greeting_matches_the_sample_call() -> None:
    assert greeting("Sharma Kirana Store") == "Namaste, Sharma Kirana Store. Bataiye, kya chahiye?"
