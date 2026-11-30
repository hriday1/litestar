from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass, field, replace
from typing import Annotated

import pytest

from litestar import get, post
from litestar.dto import DataclassDTO, DTOConfig, DTOField
from litestar.dto._backend import DTOBackend
from litestar.dto.data_structures import DTOFieldDefinition
from litestar.dto.field import Mark
from litestar.params import JSONBody
from litestar.testing import create_test_client
from litestar.types.protocols import DataclassProtocol


@dataclass
class DCNode:
    id: int
    name: str
    parent: DCNode | None = None
    children: list[DCNode] = field(default_factory=list)
    links: dict[str, DCNode] = field(default_factory=dict)


@dataclass
class DCRequiredChild:
    child: DCRequiredChild | None


class EqualModelMeta(type):
    def __eq__(self, other: object) -> bool:
        return isinstance(other, EqualModelMeta)

    def __hash__(self) -> int:
        return 0


@dataclass
class EqualFirst(metaclass=EqualModelMeta):
    first: int


@dataclass
class EqualSecond(metaclass=EqualModelMeta):
    second: str


@dataclass
class DCEqualChildren:
    one: EqualFirst
    two: EqualSecond


@dataclass
class DCFieldGeneratorRecord:
    public_value: int
    editable_value: int


class FieldGeneratorDTO(DataclassDTO[DCFieldGeneratorRecord]):
    @classmethod
    def generate_field_definitions(
        cls, model_type: type[DataclassProtocol]
    ) -> Generator[DTOFieldDefinition, None, None]:
        shared_metadata = DTOField()
        for field_definition in super().generate_field_definitions(model_type):
            shared_metadata.mark = Mark.WRITE_ONLY if field_definition.name == "editable_value" else None
            yield replace(field_definition, dto_field=shared_metadata)


def test_recursive_dto_accepts_empty_child_at_depth_limit() -> None:
    dto = DataclassDTO[Annotated[DCRequiredChild, DTOConfig(max_nested_depth=1)]]

    @post("/", dto=dto, sync_to_thread=False)
    def handler(data: JSONBody[DCRequiredChild]) -> bool:
        return data.child is not None

    with create_test_client(handler) as client:
        response = client.post("/", json={"child": {}})

    assert response.status_code == 201
    assert response.json() is True


def test_dto_keeps_field_definitions_of_distinct_models_that_compare_equal() -> None:
    @get("/", return_dto=DataclassDTO[DCEqualChildren], sync_to_thread=False)
    def handler() -> DCEqualChildren:
        return DCEqualChildren(EqualFirst(1), EqualSecond("two"))

    with create_test_client(handler) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"one": {"first": 1}, "two": {"second": "two"}}


def test_dto_consumes_custom_field_generator_one_yield_at_a_time() -> None:
    @get("/", return_dto=FieldGeneratorDTO, sync_to_thread=False)
    def handler() -> DCFieldGeneratorRecord:
        return DCFieldGeneratorRecord(1, 2)

    with create_test_client(handler) as client:
        response = client.get("/")
        schemas = client.app.openapi_schema.to_schema()["components"]["schemas"]

    assert response.status_code == 200
    assert response.json() == {"public_value": 1}
    assert [schema["properties"] for schema in schemas.values()] == [{"public_value": {"type": "integer"}}]


def test_recursive_dto_keeps_distinct_openapi_components(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DTOBackend, "_seen_model_names", set())
    dto = DataclassDTO[Annotated[DCNode, DTOConfig(max_nested_depth=4)]]

    @get("/tree", return_dto=dto, sync_to_thread=False)
    def get_tree() -> DCNode:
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
