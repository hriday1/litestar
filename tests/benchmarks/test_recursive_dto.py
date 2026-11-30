"""Measure cold backend construction for recursive DTOs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any

import msgspec
import pytest
from pytest_codspeed import BenchmarkFixture

from litestar.dto import AbstractDTO, DataclassDTO, DTOConfig, MsgspecDTO
from litestar.dto._backend import DTOBackend
from litestar.serialization import encode_json
from litestar.typing import FieldDefinition

pytestmark = pytest.mark.benchmark


@dataclass
class ListNode:
    """A dataclass with a recursive list field."""

    name: str
    parent: ListNode | None = None
    children: list[ListNode] | None = None


@dataclass
class MappingNode:
    """A dataclass with a recursive mapping field."""

    name: str
    parent: MappingNode | None = None
    children: dict[str, MappingNode] | None = None


class StructNode(msgspec.Struct):
    """A msgspec model with a recursive list field."""

    name: str
    parent: StructNode | None = None
    children: list[StructNode] | None = None


@pytest.mark.parametrize("depth", [2, 6])
@pytest.mark.parametrize(
    ("dto_base", "model"),
    [(DataclassDTO, ListNode), (DataclassDTO, MappingNode), (MsgspecDTO, StructNode)],
    ids=["dataclass-list", "dataclass-mapping", "msgspec-list"],
)
def test_recursive_dto_cold_init(
    benchmark: BenchmarkFixture, depth: int, dto_base: type[AbstractDTO[Any]], model: type
) -> None:
    """Time a fresh backend, then check that it can transfer a nested child."""
    dto = dto_base.__class_getitem__(Annotated[model, DTOConfig(max_nested_depth=depth)])
    field_definition = FieldDefinition.from_annotation(model)
    seen_model_names = DTOBackend._seen_model_names

    def setup() -> tuple[tuple[()], dict[str, object]]:
        """Reset model name registration outside the timed interval."""
        DTOBackend._seen_model_names = set()
        return (), {}

    try:
        # Analysis modes require one iteration; the walltime instrument can repeat
        # this entirely fresh construction across independent benchmark samples.
        backend = benchmark.pedantic(
            lambda: dto.create_for_field_definition(field_definition, handler_id="recursive-dto"),
            setup=setup,
            rounds=1,
            iterations=1,
        )
    finally:
        DTOBackend._seen_model_names = seen_model_names

    assert isinstance(backend, DTOBackend)
    if model is MappingNode:
        root = MappingNode(name="root", children={"item": MappingNode(name="leaf")})
    else:
        root = model(name="root", children=[model(name="leaf")])
    assert b'"name":"leaf"' in encode_json(backend.encode_data(root))
