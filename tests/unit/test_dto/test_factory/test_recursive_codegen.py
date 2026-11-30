from __future__ import annotations

import gc
import inspect
import linecache
from collections.abc import Generator
from dataclasses import dataclass, field, replace
from typing import Annotated

import pytest

from litestar import get, post
from litestar.dto import DataclassDTO, DTOConfig, DTOField
from litestar.dto._backend import DTOBackend
from litestar.dto._codegen_backend import TransferFunctionFactory, _CompilationCache
from litestar.dto.data_structures import DTOFieldDefinition
from litestar.dto.field import Mark
from litestar.params import JSONBody
from litestar.testing import create_test_client
from litestar.types.protocols import DataclassProtocol


@dataclass
class DCNode:
    """A recursive node referenced by individual fields, lists, and mappings."""

    id: int
    name: str
    parent: DCNode | None = None
    children: list[DCNode] = field(default_factory=list)
    links: dict[str, DCNode] = field(default_factory=dict)


@dataclass
class DCRequiredChild:
    """A recursive model with a required but nullable child."""

    child: DCRequiredChild | None


@dataclass
class DCCompositeChildren:
    """A node whose containers hold composite transfer types."""

    children: list[DCNode | None]
    groups: dict[str, list[DCNode]]


class EqualModelMeta(type):
    """Make distinct model classes compare equal."""

    def __eq__(self, other: object) -> bool:
        """Treat other classes using this metaclass as equal."""
        return isinstance(other, EqualModelMeta)

    def __hash__(self) -> int:
        """Give all classes using this metaclass the same hash."""
        return 0


@dataclass
class EqualFirst(metaclass=EqualModelMeta):
    """The first of two distinct but equal models."""

    first: int


@dataclass
class EqualSecond(metaclass=EqualModelMeta):
    """The second equal model, with a different field."""

    second: str


@dataclass
class DCEqualChildren:
    """A model containing two distinct but equal child model types."""

    one: EqualFirst
    two: EqualSecond


@dataclass
class DCFieldGeneratorRecord:
    """A record whose DTO customizes field visibility."""

    public_value: int
    editable_value: int


class FieldGeneratorDTO(DataclassDTO[DCFieldGeneratorRecord]):
    """Yield fields whose visibility varies through a shared metadata object."""

    @classmethod
    def generate_field_definitions(
        cls, model_type: type[DataclassProtocol]
    ) -> Generator[DTOFieldDefinition, None, None]:
        """Set the visibility on the shared metadata before yielding each field."""
        shared_metadata = DTOField()
        for field_definition in super().generate_field_definitions(model_type):
            shared_metadata.mark = Mark.WRITE_ONLY if field_definition.name == "editable_value" else None
            yield replace(field_definition, dto_field=shared_metadata)


def test_recursive_dto_accepts_empty_child_at_depth_limit() -> None:
    """Decode an empty child at the nesting limit without constructing deeper nodes."""
    dto = DataclassDTO[Annotated[DCRequiredChild, DTOConfig(max_nested_depth=1)]]

    @post("/", dto=dto, sync_to_thread=False)
    def handler(data: JSONBody[DCRequiredChild]) -> bool:
        """Report whether decoding preserved the child."""
        return data.child is not None

    with create_test_client(handler) as client:
        response = client.post("/", json={"child": {}})

    assert response.status_code == 201
    assert response.json() is True


def test_dto_keeps_field_definitions_of_distinct_models_that_compare_equal() -> None:
    """Keep different children distinct when their model classes compare equal."""

    @get("/", return_dto=DataclassDTO[DCEqualChildren], sync_to_thread=False)
    def handler() -> DCEqualChildren:
        """Return both equal model types with their own values."""
        return DCEqualChildren(EqualFirst(1), EqualSecond("two"))

    with create_test_client(handler) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"one": {"first": 1}, "two": {"second": "two"}}


def test_dto_consumes_custom_field_generator_one_yield_at_a_time() -> None:
    """Read field metadata before advancing a generator that modifies it."""

    @get("/", return_dto=FieldGeneratorDTO, sync_to_thread=False)
    def handler() -> DCFieldGeneratorRecord:
        """Return the public and write-only field values."""
        return DCFieldGeneratorRecord(1, 2)

    with create_test_client(handler) as client:
        response = client.get("/")
        schemas = client.app.openapi_schema.to_schema()["components"]["schemas"]

    assert response.status_code == 200
    assert response.json() == {"public_value": 1}
    assert [schema["properties"] for schema in schemas.values()] == [{"public_value": {"type": "integer"}}]


def test_recursive_dto_keeps_distinct_openapi_components(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep distinct schema references for recursive fields with different paths."""
    monkeypatch.setattr(DTOBackend, "_seen_model_names", set())
    dto = DataclassDTO[Annotated[DCNode, DTOConfig(max_nested_depth=4)]]

    @get("/tree", return_dto=dto, sync_to_thread=False)
    def get_tree() -> DCNode:
        """Return a root node whose DTO describes all recursive fields."""
        return DCNode(id=1, name="root")

    with create_test_client(get_tree) as client:
        response = client.get("/tree")
        schema = client.app.openapi_schema.to_schema()

    assert response.status_code == 200
    components = schema["components"]["schemas"]
    assert len(components) == 1 + 3 + 9 + 27 + 81
    properties = components["GetTreeDCNodeResponseBody"]["properties"]
    refs = {
        properties["parent"]["oneOf"][0]["$ref"],
        properties["children"]["items"]["$ref"],
        properties["links"]["additionalProperties"]["$ref"],
    }
    assert len(refs) == 3
    assert all(ref.removeprefix("#/components/schemas/") in components for ref in refs)


def test_dto_transfers_nullable_list_elements_and_lists_inside_mappings() -> None:
    """Transfer composite container values in both request and response directions."""

    @post("/", dto=DataclassDTO[DCCompositeChildren], sync_to_thread=False)
    def handler(data: JSONBody[DCCompositeChildren]) -> DCCompositeChildren:
        """Check that nested values were decoded as domain models, then return them."""
        assert isinstance(data.children[0], DCNode)
        assert data.children[1] is None
        assert isinstance(data.groups["team"][0], DCNode)
        return data

    child = {"id": 1, "name": "leaf"}
    with create_test_client(handler) as client:
        response = client.post("/", json={"children": [child, None], "groups": {"team": [child]}})

    assert response.status_code == 201
    result = response.json()
    assert result["children"][0]["name"] == "leaf"
    assert result["children"][1] is None
    assert result["groups"]["team"][0]["id"] == 1


def test_generated_transfers_share_source_and_keep_their_own_code_and_globals() -> None:
    """Keep one source entry and independent state for each generated transfer."""
    cache = _CompilationCache()
    to_tuple = TransferFunctionFactory.create_transfer_data(
        destination_type=tuple,
        field_definitions=(),
        is_data_field=False,
        attribute_accessor=getattr,
        compilation_cache=cache,
    )
    to_set = TransferFunctionFactory.create_transfer_data(
        destination_type=set,
        field_definitions=(),
        is_data_field=False,
        attribute_accessor=getattr,
        compilation_cache=cache,
    )
    filename = inspect.getfile(to_tuple)
    assert filename == inspect.getfile(to_set)
    assert inspect.isfunction(to_tuple) and inspect.isfunction(to_set)
    assert to_tuple.__code__ is not to_set.__code__
    assert isinstance(to_tuple({}), tuple)
    assert isinstance(to_set({}), set)
    assert linecache.getlines(filename)[0].startswith("def func(")

    del cache, to_tuple
    gc.collect()
    assert linecache.getlines(filename)

    del to_set
    gc.collect()

    assert not linecache.getlines(filename)
