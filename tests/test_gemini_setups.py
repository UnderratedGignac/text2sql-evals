from pathlib import Path

from text2sql_evals.app.config import load_setups

REPO = Path(__file__).resolve().parents[1]


def test_gemini_setups_use_the_openai_compatible_endpoint_and_a_key_variable_name():
    setups = load_setups(REPO / "setups.gemini.toml")
    assert set(setups) == {"S1", "S2", "S3", "S4"}
    for setup in setups.values():
        assert setup.base_url.startswith("https://generativelanguage.googleapis.com/")
        assert setup.api_key_env == "GEMINI_API_KEY"


def test_small_setups_use_gemma_which_is_free_only_and_rejects_a_reasoning_parameter():
    setups = load_setups(REPO / "setups.gemini.toml")
    for setup_id in ("S1", "S2", "S3"):
        setup = setups[setup_id]
        assert setup.model == "gemma-4-26b-a4b-it"
        assert setup.price_in_per_m == 0 and setup.price_out_per_m == 0
        assert setup.extra_body == {}  # a real call returned HTTP 400 for reasoning_effort
        # Gemma writes its reasoning inline; 1024 tokens ended bird-0 mid-<thought> (length).
        assert setup.max_tokens >= 8192


def test_strong_setup_uses_flash_lite_with_the_minimal_thinking_level():
    s4 = load_setups(REPO / "setups.gemini.toml")["S4"]
    assert s4.model == "gemini-3.1-flash-lite"
    assert s4.extra_body == {"reasoning_effort": "minimal"}
    assert s4.price_in_per_m > 0 and s4.price_out_per_m > 0  # paid-tier upper bound


def test_gemini_setups_keep_the_same_pipelines_and_prompts_as_the_paid_ones():
    paid = load_setups(REPO / "setups.toml")
    gemini = load_setups(REPO / "setups.gemini.toml")
    for setup_id, setup in gemini.items():
        assert setup.pipeline == paid[setup_id].pipeline
        assert setup.template == paid[setup_id].template
        assert setup.retry_template == paid[setup_id].retry_template


def test_gemini_setups_file_never_contains_a_key_value():
    text = (REPO / "setups.gemini.toml").read_text(encoding="utf-8")
    assert "AIza" not in text and "AQ." not in text
