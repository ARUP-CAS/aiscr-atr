"""Loading the pipeline configuration and building adapters from it."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from atr import registry
from atr.ports.types import BlockType

# Ports the pipeline cannot run without. The others are optional.
REQUIRED_PORTS = (
    "page_source",
    "renderer",
    "text_layer",
    "text_layer_judge",
    "router",
    "layout",
    "text_assigner",
    "assembler",
)


@dataclass(frozen=True)
class AdapterSpec:
    adapter: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineConfig:
    adapters: dict[str, AdapterSpec]
    # block type → recognizer name (key in `recognizers`); a type without an entry is not recognized
    recognize: dict[BlockType, str]
    recognizers: dict[str, AdapterSpec]
    render_dpi: float = 200.0
    # Pixel cap for a rendered page; large formats (A0) are rendered at a lower DPI.
    max_page_pixels: int = 40_000_000
    crop_padding_pt: float = 2.0
    # How many blocks of one page are recognized concurrently (model services handle batches).
    recognize_concurrency: int = 1
    # In the block crop, white out parts that belong to neighbouring readable blocks.
    mask_neighbours: bool = True
    # A page with a text layer goes to OCR when the text covers less than this share of the area
    # of readable layout blocks (incomplete layer).
    min_text_coverage: float = 0.6
    # Validate the output against the atr/docproc-json schema (atr/schema/) before returning it.
    validate_output: bool = True


class ConfigError(ValueError):
    pass


def _spec(raw: Any, where: str) -> AdapterSpec:
    if not isinstance(raw, dict) or "adapter" not in raw:
        raise ConfigError(f"{where}: expected a mapping with key 'adapter'")
    return AdapterSpec(adapter=str(raw["adapter"]), params=dict(raw.get("params") or {}))


def parse(raw: dict[str, Any]) -> PipelineConfig:
    ports = raw.get("ports") or {}
    # Recognizers are configured separately in `recognizers`; they do not belong among the ports.
    unknown = set(ports) - (set(registry.PORTS) - {"recognizer"})
    if unknown:
        raise ConfigError(f"unknown ports in configuration: {', '.join(sorted(unknown))}")
    missing = [p for p in REQUIRED_PORTS if p not in ports]
    if missing:
        raise ConfigError(f"missing required ports: {', '.join(missing)}")
    adapters = {port: _spec(spec, f"ports.{port}") for port, spec in ports.items()}

    recognizers = {
        name: _spec(spec, f"recognizers.{name}") for name, spec in (raw.get("recognizers") or {}).items()
    }
    recognize: dict[BlockType, str] = {}
    for type_name, recognizer in (raw.get("recognize") or {}).items():
        try:
            block_type = BlockType(type_name)
        except ValueError:
            raise ConfigError(f"recognize: unknown block type {type_name!r}") from None
        if recognizer not in recognizers:
            raise ConfigError(f"recognize.{type_name}: recognizer {recognizer!r} is not in 'recognizers'")
        recognize[block_type] = recognizer

    pipeline = raw.get("pipeline") or {}
    return PipelineConfig(
        adapters=adapters,
        recognize=recognize,
        recognizers=recognizers,
        render_dpi=float(pipeline.get("render_dpi", 200)),
        max_page_pixels=int(pipeline.get("max_page_pixels", 40_000_000)),
        crop_padding_pt=float(pipeline.get("crop_padding_pt", 2)),
        recognize_concurrency=int(pipeline.get("recognize_concurrency", 1)),
        mask_neighbours=bool(pipeline.get("mask_neighbours", True)),
        min_text_coverage=float(pipeline.get("min_text_coverage", 0.6)),
        validate_output=bool(pipeline.get("validate_output", True)),
    )


_ENV = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def _expand(text: str) -> str:
    """${VARIABLE} and ${VARIABLE:-default} from the environment, so service URLs can be changed without editing the file."""

    def repl(m: re.Match) -> str:
        value = os.environ.get(m.group(1))
        if value is None:
            if m.group(2) is None:
                raise ConfigError(f"environment variable {m.group(1)} is not set")
            return m.group(2)
        return value

    return _ENV.sub(repl, text)


def load(path: str | Path) -> PipelineConfig:
    with open(path, encoding="utf-8") as fh:
        return parse(yaml.safe_load(_expand(fh.read())) or {})


@dataclass
class Components:
    """Adapters built according to the configuration."""

    adapters: dict[str, Any]
    recognizers: dict[str, Any]

    def get(self, port: str) -> Any | None:
        return self.adapters.get(port)

    def __getitem__(self, port: str) -> Any:
        return self.adapters[port]


def build(config: PipelineConfig) -> Components:
    adapters = {port: registry.create(port, s.adapter, s.params) for port, s in config.adapters.items()}
    recognizers = {
        name: registry.create("recognizer", s.adapter, s.params) for name, s in config.recognizers.items()
    }
    return Components(adapters=adapters, recognizers=recognizers)
