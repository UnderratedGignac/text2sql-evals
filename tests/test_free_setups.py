from pathlib import Path

from text2sql_evals.app.config import load_setups

REPO = Path(__file__).resolve().parents[1]


def test_free_setups_only_name_free_models_at_zero_price():
    setups = load_setups(REPO / "setups.free.toml")
    assert set(setups) == {"S1", "S2", "S3"}
    for setup in setups.values():
        assert setup.model.endswith(":free")
        assert setup.price_in_per_m == 0 and setup.price_out_per_m == 0
        assert setup.api_key_env == "OPENROUTER_API_KEY"


def test_openrouter_setups_ask_for_usage_accounting_through_extra_body():
    for name in ("setups.toml", "setups.free.toml"):
        for setup in load_setups(REPO / name).values():
            assert setup.extra_body["usage"] == {"include": True}, name


def test_free_setups_keep_the_same_pipelines_and_prompts_as_the_paid_ones():
    paid = load_setups(REPO / "setups.toml")
    free = load_setups(REPO / "setups.free.toml")
    for setup_id, setup in free.items():
        assert setup.pipeline == paid[setup_id].pipeline
        assert setup.template == paid[setup_id].template
        assert setup.retry_template == paid[setup_id].retry_template
    assert len({s.model for s in free.values()}) == 1
