"""Setup declarations loaded from ``setups.toml``."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

PIPELINES = ("full", "linked", "linked_retry")
_REQUIRED = (
    "model",
    "base_url",
    "api_key_env",
    "pipeline",
    "template",
    "price_in_per_m",
    "price_out_per_m",
)


@dataclass(frozen=True)
class SetupConfig:
    id: str
    model: str
    base_url: str
    api_key_env: str
    pipeline: Literal["full", "linked", "linked_retry"]
    template: str  # the prompt template text, read from the file named in setups.toml
    retry_template: str | None
    price_in_per_m: float
    price_out_per_m: float
    use_evidence: bool = True
    extra_body: dict = field(default_factory=dict)
    max_tokens: int = 1024


def load_setups(path: Path) -> dict[str, SetupConfig]:
    """Parse ``setups.toml``. Template paths are relative to the TOML file's folder."""
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    base = path.parent
    setups: dict[str, SetupConfig] = {}
    for setup_id, entry in raw.items():
        for key in _REQUIRED:
            if key not in entry:
                raise ValueError(f"setup {setup_id}: missing required field '{key}'")
        pipeline = entry["pipeline"]
        if pipeline not in PIPELINES:
            raise ValueError(
                f"setup {setup_id}: unknown pipeline '{pipeline}' (expected one of {PIPELINES})"
            )
        retry_file = entry.get("retry_template")
        if pipeline == "linked_retry" and not retry_file:
            raise ValueError(f"setup {setup_id}: pipeline 'linked_retry' needs a retry_template")
        setups[setup_id] = SetupConfig(
            id=setup_id,
            model=entry["model"],
            base_url=entry["base_url"],
            api_key_env=entry["api_key_env"],
            pipeline=cast(Literal["full", "linked", "linked_retry"], pipeline),
            template=(base / entry["template"]).read_text(encoding="utf-8"),
            retry_template=(base / retry_file).read_text(encoding="utf-8") if retry_file else None,
            price_in_per_m=float(entry["price_in_per_m"]),
            price_out_per_m=float(entry["price_out_per_m"]),
            use_evidence=bool(entry.get("use_evidence", True)),
            extra_body=dict(entry.get("extra_body", {})),
            max_tokens=int(entry.get("max_tokens", 1024)),
        )
    return setups
