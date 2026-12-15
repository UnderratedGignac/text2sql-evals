from pathlib import Path

from text2sql_evals.app.config import load_setups

REPO = Path(__file__).resolve().parents[1]


def test_gemini_setups_use_the_openai_compatible_endpoint_and_a_key_variable_name():
    setups = load_setups(REPO / "setups.gemini.toml")
    assert set(setups) == {"S1", "S2", "S3"}
    for setup in setups.values():
        assert setup.base_url.startswith("https://generativelanguage.googleapis.com/")
        assert setup.api_key_env == "GEMINI_API_KEY"
        # Gemini 3 cannot switch thinking off; the lowest level keeps tokens and latency down.
        assert setup.extra_body == {"reasoning_effort": "minimal"}


def test_gemini_setups_keep_the_same_pipelines_and_prompts_as_the_paid_ones():
    paid = load_setups(REPO / "setups.toml")
    gemini = load_setups(REPO / "setups.gemini.toml")
    for setup_id, setup in gemini.items():
        assert setup.pipeline == paid[setup_id].pipeline
        assert setup.template == paid[setup_id].template
        assert setup.retry_template == paid[setup_id].retry_template
    assert len({s.model for s in gemini.values()}) == 1


def test_gemini_setups_file_never_contains_a_key_value():
    text = (REPO / "setups.gemini.toml").read_text(encoding="utf-8")
    assert "AIza" not in text
