# pyright: reportUnnecessaryTypeIgnoreComment=false

"""DTO backends do the heavy lifting of decoding and validating raw bytes into domain models, and
back again, to bytes.
"""

from __future__ import annotations

import itertools
import linecache
import re
import secrets
import weakref
from collections.abc import Callable, Generator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    TypeAlias,
)

from msgspec import UNSET

from litestar.dto._types import (
    CollectionType,
    MappingType,
    SimpleType,
    TransferDTOFieldDefinition,
    TransferType,
    UnionType,
)

if TYPE_CHECKING:
    from litestar.typing import FieldDefinition

__all__ = ("TransferFunctionFactory",)

_RE_INDEX_ACCESS = re.compile(r"\[['\"](\w+?)['\"]]")
_fn_namespace = secrets.token_hex(8)
_fn_counter = itertools.count()
_CompiledFunctionsCache: TypeAlias = dict[Any, tuple[Any, Callable[[Any], Any]]]


def _annotation_cache_key(annotation: Any) -> Any:
    try:
        hash(annotation)
    except TypeError:
        return ("unhashable", id(annotation))
    return ("hashable", type(annotation), annotation)


def _transfer_type_cache_key(transfer_type: TransferType) -> Any:
    if isinstance(transfer_type, SimpleType):
        return (
            "simple",
            _annotation_cache_key(transfer_type.field_definition.annotation),
            id(transfer_type.nested_field_info) if transfer_type.nested_field_info is not None else None,
        )
    if isinstance(transfer_type, CollectionType):
        return (
            "collection",
            _annotation_cache_key(transfer_type.field_definition.instantiable_origin),
            transfer_type.has_nested,
            _transfer_type_cache_key(transfer_type.inner_type),
        )
    if isinstance(transfer_type, MappingType):
        return (
            "mapping",
            _annotation_cache_key(transfer_type.field_definition.instantiable_origin),
            transfer_type.has_nested,
            _transfer_type_cache_key(transfer_type.value_type),
        )
    if isinstance(transfer_type, UnionType):
        return (
            "union",
            transfer_type.has_nested,
            tuple(_transfer_type_cache_key(t) for t in transfer_type.inner_types),
        )
    return ("other", id(transfer_type))


class FieldAccessManager(Protocol):
    def __call__(self, source_name: str, field_name: str, expect_optional: bool) -> AbstractContextManager[str]: ...


class TransferFunctionFactory:
    __slots__ = (
        "_body_lines",
        "_compiled_functions",
        "_fn_locals",
        "_global_ids",
        "_indentation",
        "_name_counters",
        "attribute_accessor",
        "attribute_accessor_name",
        "is_data_field",
        "names",
        "nested_as_dict",
    )

    def __init__(
        self,
        is_data_field: bool,
        nested_as_dict: bool,
        attribute_accessor: Callable[[object, str], Any],
        compiled_functions: _CompiledFunctionsCache | None = None,
    ) -> None:
        self.attribute_accessor = attribute_accessor
        self.is_data_field = is_data_field
        self._compiled_functions: _CompiledFunctionsCache = compiled_functions if compiled_functions is not None else {}
        self._fn_locals: dict[str, Any] = {
            "Mapping": Mapping,
            "UNSET": UNSET,
        }
        self._global_ids: dict[int, str] = {
            id(Mapping): "Mapping",
            id(UNSET): "UNSET",
        }
        self._name_counters: dict[str, int] = {}
        self.names: set[str] = set()
        if attribute_accessor is not getattr:
            self.attribute_accessor_name: str | None = self._add_to_fn_globals("__getattr_impl", attribute_accessor)
        else:
            self.attribute_accessor_name = None
        self._indentation = 1
        self._body_lines: list[str] = []
        self.nested_as_dict = nested_as_dict

    def _next_unique_name(self, prefix: str) -> str:
        idx = self._name_counters.get(prefix, 0)
        while (candidate := f"{prefix}_{idx}") in self.names or candidate in self._fn_locals:
            idx += 1
        self._name_counters[prefix] = idx + 1
        return candidate

    def _add_to_fn_globals(self, name: str, value: Any) -> str:
        obj_id = id(value)
        if (existing := self._global_ids.get(obj_id)) is not None:
            return existing
        unique_name = self._next_unique_name(name)
        self._fn_locals[unique_name] = value
        self._global_ids[obj_id] = unique_name
        return unique_name

    def _create_local_name(self, name: str) -> str:
        unique_name = self._next_unique_name(name)
        self.names.add(unique_name)
        return unique_name

    def _make_function(
        self,
        source_value_name: str,
        return_value_name: str,
        fn_name: str = "func",
    ) -> Callable[[Any], Any]:
        """Wrap the current body contents in a function definition and turn it into a callable object"""
        body = "".join(self._body_lines)
        source = f"def {fn_name}({source_value_name}):\n{body} return {return_value_name}"
        ctx: dict[str, Any] = {**self._fn_locals}

        # Keep filenames distinct if a module reload resets the counter while
        # previously generated functions are still live.
        file_name = f"dto_transfer_function_{_fn_namespace}_{next(_fn_counter)}"
        code = compile(source, file_name, "exec")
        exec(code, ctx)  # noqa: S102
        fn: Callable[[Any], Any] = ctx[fn_name]

        # Publish source for tracebacks only after compilation succeeds.
        linecache.cache[file_name] = (
            len(source),
            None,  # mtime: not applicable
            [line + "\n" for line in source.splitlines()],
            file_name,
        )
        weakref.finalize(fn, linecache.cache.pop, file_name, None)
        return fn

    def _add_stmt(self, stmt: str) -> None:
        self._body_lines.append(f"{' ' * self._indentation}{stmt}\n")

    @contextmanager
    def _start_block(self, expr: str | None = None) -> Generator[None, None, None]:
        """Start an indented block. If `expr` is given, use it as the "opening line"
        of the block.
        """
        if expr is not None:
            self._add_stmt(expr)
        self._indentation += 1
        yield
        self._indentation -= 1

    @contextmanager
    def _try_except_pass(self, exception: str) -> Generator[None, None, None]:
        """Enter a `try / except / pass` block. Content written while inside this context
        will go into the `try` block.
        """
        with self._start_block("try:"):
            yield
        with self._start_block(expr=f"except {exception}:"):
            self._add_stmt("pass")

    @contextmanager
    def _access_mapping_item(
        self, source_name: str, field_name: str, expect_optional: bool
    ) -> Generator[str, None, None]:
        """Enter a context within which an item of a mapping can be accessed safely,
        i.e. only if it is contained within that mapping.
        Yields an expression that accesses the mapping item. Content written while
        within this context can use this expression to access the desired value.
        """
        value_expr = f"{source_name}['{field_name}']"

        # if we expect an optional item, it's faster to check if it exists beforehand
        if expect_optional:
            with self._start_block(f"if '{field_name}' in {source_name}:"):
                yield value_expr
        # the happy path of a try/except will be faster than that, so we use that if
        # we expect a value
        else:
            with self._try_except_pass("KeyError"):
                yield value_expr

    @contextmanager
    def _access_attribute(self, source_name: str, field_name: str, expect_optional: bool) -> Generator[str, None, None]:
        """Enter a context within which an attribute of an object can be accessed
        safely, i.e. only if the object actually has the attribute.
        Yields an expression that retrieves the object attribute. Content written while
        within this context can use this expression to access the desired value.
        """

        if self.attribute_accessor_name:
            value_expr = f"{self.attribute_accessor_name}({source_name}, '{field_name}')"
        else:
            value_expr = f"{source_name}.{field_name}"

        # if we expect an optional attribute it's faster to check with hasattr
        if expect_optional:
            with self._start_block(f"if hasattr({source_name}, '{field_name}'):"):
                yield value_expr
        # the happy path of a try/except will be faster than that, so we use that if
        # we expect a value
        else:
            with self._try_except_pass("AttributeError"):
                yield value_expr

    def _get_or_create_transfer_instance_fn(
        self,
        field_definitions: tuple[TransferDTOFieldDefinition, ...],
        destination_type: type[Any],
        nested_as_dict: bool,
    ) -> Callable[[Any], Any]:
        cache_key = ("instance", id(field_definitions), id(destination_type), nested_as_dict, self.is_data_field)
        if (cached := self._compiled_functions.get(cache_key)) is not None:
            return cached[1]
        fn = TransferFunctionFactory.create_transfer_instance_data(
            field_definitions=field_definitions,
            destination_type=destination_type,
            is_data_field=self.is_data_field,
            attribute_accessor=self.attribute_accessor,
            nested_as_dict=nested_as_dict,
            compiled_functions=self._compiled_functions,
        )
        self._compiled_functions[cache_key] = ((field_definitions, destination_type), fn)
        return fn

    def _get_or_create_transfer_type_fn(self, transfer_type: TransferType) -> Callable[[Any], Any]:
        if isinstance(transfer_type, SimpleType) and transfer_type.nested_field_info is not None:
            destination_type: type[Any] = (
                transfer_type.field_definition.annotation
                if self.is_data_field
                else transfer_type.nested_field_info.model
            )
            return self._get_or_create_transfer_instance_fn(
                field_definitions=transfer_type.nested_field_info.field_definitions,
                destination_type=destination_type,
                nested_as_dict=False,
            )

        cache_key = ("type", _transfer_type_cache_key(transfer_type), self.is_data_field)
        if (cached := self._compiled_functions.get(cache_key)) is not None:
            return cached[1]
        fn = TransferFunctionFactory.create_transfer_type_data(
            transfer_type=transfer_type,
            is_data_field=self.is_data_field,
            attribute_accessor=self.attribute_accessor,
            compiled_functions=self._compiled_functions,
        )
        self._compiled_functions[cache_key] = (transfer_type, fn)
        return fn

    @classmethod
    def create_transfer_instance_data(
        cls,
        field_definitions: tuple[TransferDTOFieldDefinition, ...],
        destination_type: type[Any],
        is_data_field: bool,
        attribute_accessor: Callable[[object, str], Any],
        nested_as_dict: bool | None = None,
        compiled_functions: _CompiledFunctionsCache | None = None,
    ) -> Callable[[Any], Any]:
        resolved_nested_as_dict = destination_type is dict if nested_as_dict is None else nested_as_dict
        if compiled_functions is not None:
            cache_key = (
                "instance",
                id(field_definitions),
                id(destination_type),
                resolved_nested_as_dict,
                is_data_field,
            )
            if (cached := compiled_functions.get(cache_key)) is not None:
                return cached[1]
        else:
            cache_key = None

        factory = cls(
            is_data_field=is_data_field,
            nested_as_dict=resolved_nested_as_dict,
            attribute_accessor=attribute_accessor,
            compiled_functions=compiled_functions,
        )
        tmp_return_type_name = factory._create_local_name("tmp_return_type")
        source_instance_name = factory._create_local_name("source_instance")
        destination_type_name = factory._add_to_fn_globals("destination_type", destination_type)
        factory._create_transfer_instance_data(
            tmp_return_type_name=tmp_return_type_name,
            source_instance_name=source_instance_name,
            destination_type_name=destination_type_name,
            field_definitions=field_definitions,
            destination_type_is_dict=destination_type is dict,
        )
        fn = factory._make_function(source_value_name=source_instance_name, return_value_name=tmp_return_type_name)
        if compiled_functions is not None and cache_key is not None:
            compiled_functions[cache_key] = ((field_definitions, destination_type), fn)
        return fn

    @classmethod
    def create_transfer_type_data(
        cls,
        transfer_type: TransferType,
        is_data_field: bool,
        attribute_accessor: Callable[[object, str], Any],
        compiled_functions: _CompiledFunctionsCache | None = None,
    ) -> Callable[[Any], Any]:
        factory = cls(
            is_data_field=is_data_field,
            nested_as_dict=False,
            attribute_accessor=attribute_accessor,
            compiled_functions=compiled_functions,
        )
        tmp_return_type_name = factory._create_local_name("tmp_return_type")
        source_value_name = factory._create_local_name("source_value")
        factory._create_transfer_type_data_body(
            transfer_type=transfer_type,
            nested_as_dict=False,
            assignment_target=tmp_return_type_name,
            source_value_name=source_value_name,
        )
        return factory._make_function(source_value_name=source_value_name, return_value_name=tmp_return_type_name)

    @classmethod
    def create_transfer_data(
        cls,
        *,
        destination_type: type[Any],
        field_definitions: tuple[TransferDTOFieldDefinition, ...],
        is_data_field: bool,
        field_definition: FieldDefinition | None = None,
        attribute_accessor: Callable[[object, str], Any],
        compiled_functions: _CompiledFunctionsCache | None = None,
    ) -> Callable[[Any], Any]:
        if field_definition and field_definition.is_non_string_collection:
            factory = cls(
                is_data_field=is_data_field,
                nested_as_dict=False,
                attribute_accessor=attribute_accessor,
                compiled_functions=compiled_functions,
            )
            source_value_name = factory._create_local_name("source_value")
            return_value_name = factory._create_local_name("tmp_return_value")
            factory._create_transfer_data_body_nested(
                field_definitions=field_definitions,
                field_definition=field_definition,
                destination_type=destination_type,
                source_data_name=source_value_name,
                assignment_target=return_value_name,
            )
            return factory._make_function(source_value_name=source_value_name, return_value_name=return_value_name)

        return cls.create_transfer_instance_data(
            destination_type=destination_type,
            field_definitions=field_definitions,
            is_data_field=is_data_field,
            attribute_accessor=attribute_accessor,
            compiled_functions=compiled_functions,
        )

    def _create_transfer_data_body_nested(
        self,
        field_definition: FieldDefinition,
        field_definitions: tuple[TransferDTOFieldDefinition, ...],
        destination_type: type[Any],
        source_data_name: str,
        assignment_target: str,
    ) -> None:
        origin_name = self._add_to_fn_globals("origin", field_definition.instantiable_origin)
        transfer_func = TransferFunctionFactory.create_transfer_data(
            is_data_field=self.is_data_field,
            destination_type=destination_type,
            field_definition=field_definition.inner_types[0],
            field_definitions=field_definitions,
            attribute_accessor=self.attribute_accessor,
            compiled_functions=self._compiled_functions,
        )
        transfer_func_name = self._add_to_fn_globals("transfer_data", transfer_func)
        if field_definition.is_mapping:
            self._add_stmt(
                f"{assignment_target} = {origin_name}((key, {transfer_func_name}(item)) for key, item in {source_data_name}.items())"
            )
        else:
            self._add_stmt(
                f"{assignment_target} = {origin_name}({transfer_func_name}(item) for item in {source_data_name})"
            )

    def _create_transfer_instance_data(
        self,
        tmp_return_type_name: str,
        source_instance_name: str,
        destination_type_name: str,
        field_definitions: tuple[TransferDTOFieldDefinition, ...],
        destination_type_is_dict: bool,
    ) -> None:
        local_dict_name = self._create_local_name("unstructured_data")
        self._add_stmt(f"{local_dict_name} = {{}}")

        if field_definitions := tuple(f for f in field_definitions if self.is_data_field or not f.is_excluded):
            if len(field_definitions) > 1 and ("." in source_instance_name or "[" in source_instance_name):
                # If there's more than one field we have to access, we check if it is
                # nested. If it is nested, we assign it to a local variable to avoid
                # repeated lookups. This is only a small performance improvement for
                # regular attributes, but can be quite significant for properties or
                # other types of descriptors, where I/O may be involved, such as the
                # case for lazy loaded relationships in SQLAlchemy
                if "." in source_instance_name:
                    level_1, level_2 = source_instance_name.split(".", 1)
                else:
                    level_1, level_2, *_ = _RE_INDEX_ACCESS.split(source_instance_name, maxsplit=1)

                new_source_instance_name = self._create_local_name(f"{level_1}_{level_2}")
                self._add_stmt(f"{new_source_instance_name} = {source_instance_name}")
                source_instance_name = new_source_instance_name

            for source_type in ("mapping", "object"):
                if source_type == "mapping":
                    block_expr = f"if isinstance({source_instance_name}, Mapping):"
                    access_item = self._access_mapping_item
                else:
                    block_expr = "else:"
                    access_item = self._access_attribute

                with self._start_block(expr=block_expr):
                    self._create_transfer_instance_data_inner(
                        local_dict_name=local_dict_name,
                        field_definitions=field_definitions,
                        access_field_safe=access_item,
                        source_instance_name=source_instance_name,
                    )

        # if the destination type is a dict we can reuse our temporary dictionary of
        # unstructured data as the "return value"
        if not destination_type_is_dict:
            self._add_stmt(f"{tmp_return_type_name} = {destination_type_name}(**{local_dict_name})")
        else:
            self._add_stmt(f"{tmp_return_type_name} = {local_dict_name}")

    def _create_transfer_instance_data_inner(
        self,
        *,
        local_dict_name: str,
        field_definitions: tuple[TransferDTOFieldDefinition, ...],
        access_field_safe: FieldAccessManager,
        source_instance_name: str,
    ) -> None:
        for field_definition in field_definitions:
            with access_field_safe(
                source_name=source_instance_name,
                field_name=field_definition.name,
                expect_optional=field_definition.is_partial or field_definition.is_optional,
            ) as source_value_expr:
                if self.is_data_field and field_definition.is_partial:
                    # we assign the source value to a name here, so we can skip
                    # getting it twice from the source instance
                    source_value_name = self._create_local_name("source_value")
                    self._add_stmt(f"{source_value_name} = {source_value_expr}")
                    ctx = self._start_block(f"if {source_value_name} is not UNSET:")
                else:
                    # in these cases, we only ever access the source value once, so
                    # we can skip assigning it
                    source_value_name = source_value_expr
                    ctx = nullcontext()  # type: ignore[assignment]
                with ctx:
                    self._create_transfer_type_data_body(
                        transfer_type=field_definition.transfer_type,
                        nested_as_dict=self.nested_as_dict,
                        source_value_name=source_value_name,
                        assignment_target=f"{local_dict_name}['{field_definition.name}']",
                    )

    def _create_transfer_type_data_body(
        self,
        transfer_type: TransferType,
        nested_as_dict: bool,
        source_value_name: str,
        assignment_target: str,
    ) -> None:
        if isinstance(transfer_type, SimpleType) and transfer_type.nested_field_info:
            if nested_as_dict:
                destination_type: Any = dict
            elif self.is_data_field:
                destination_type = transfer_type.field_definition.annotation
            else:
                destination_type = transfer_type.nested_field_info.model

            transfer_instance_fn = self._get_or_create_transfer_instance_fn(
                field_definitions=transfer_type.nested_field_info.field_definitions,
                destination_type=destination_type,
                nested_as_dict=nested_as_dict,
            )
            transfer_instance_name = self._add_to_fn_globals("transfer_instance", transfer_instance_fn)
            self._add_stmt(f"{assignment_target} = {transfer_instance_name}({source_value_name})")
            return

        if isinstance(transfer_type, UnionType) and transfer_type.has_nested:
            self._create_transfer_nested_union_type_data(
                transfer_type=transfer_type,
                source_value_name=source_value_name,
                assignment_target=assignment_target,
            )
            return

        if isinstance(transfer_type, CollectionType):
            origin_name = self._add_to_fn_globals("origin", transfer_type.field_definition.instantiable_origin)
            if transfer_type.has_nested:
                transfer_type_data_fn = self._get_or_create_transfer_type_fn(transfer_type.inner_type)
                transfer_type_data_name = self._add_to_fn_globals("transfer_type_data", transfer_type_data_fn)
                self._add_stmt(
                    f"{assignment_target} = {origin_name}({transfer_type_data_name}(item) for item in {source_value_name})"
                )
                return

            self._add_stmt(f"{assignment_target} = {origin_name}({source_value_name})")
            return

        if isinstance(transfer_type, MappingType):
            origin_name = self._add_to_fn_globals("origin", transfer_type.field_definition.instantiable_origin)
            if transfer_type.has_nested:
                transfer_type_data_fn = self._get_or_create_transfer_type_fn(transfer_type.value_type)
                transfer_type_data_name = self._add_to_fn_globals("transfer_type_data", transfer_type_data_fn)
                self._add_stmt(
                    f"{assignment_target} = {origin_name}((key, {transfer_type_data_name}(item)) for key, item in {source_value_name}.items())"
                )
                return

            self._add_stmt(f"{assignment_target} = {origin_name}({source_value_name})")
            return

        self._add_stmt(f"{assignment_target} = {source_value_name}")

    def _create_transfer_nested_union_type_data(
        self,
        transfer_type: UnionType,
        source_value_name: str,
        assignment_target: str,
    ) -> None:
        simple_types = [inner_type for inner_type in transfer_type.inner_types if isinstance(inner_type, SimpleType)]
        non_simple_types = [
            inner_type for inner_type in transfer_type.inner_types if not isinstance(inner_type, SimpleType)
        ]

        if len(non_simple_types) > 1:
            # we've got something like 'Union[list[str], dict[str, int]]. Since checking against these goes beyond the
            # scope of simple 'isinstance' or 'type' checks, we cannot generate code that handles these correctly.
            # so we give up with an exception
            raise RuntimeError(
                "Multiple composite types within unions are not supported. Received: "
                f"{', '.join(str(t.field_definition.raw) for t in non_simple_types)}"
            )

        if source_value_name not in self.names:
            local_source_value_name = self._create_local_name("union_value")
            self._add_stmt(f"{local_source_value_name} = {source_value_name}")
            source_value_name = local_source_value_name

        def _handle_transfer_instance(simple_type_: SimpleType, conditional_: str) -> None:
            if simple_type_.field_definition.is_none_type:
                with self._start_block(f"{conditional_} {source_value_name} is None:"):
                    self._add_stmt(f"{assignment_target} = {source_value_name}")
                return

            field_definitions: tuple[TransferDTOFieldDefinition, ...] | None
            if simple_type_.nested_field_info and self.is_data_field:
                constraint_type = simple_type_.nested_field_info.model
                destination_type = simple_type_.field_definition.annotation
                field_definitions = simple_type_.nested_field_info.field_definitions
            else:
                constraint_type = simple_type_.field_definition.annotation
                destination_type = (
                    simple_type_.nested_field_info.model
                    if simple_type_.nested_field_info and not self.is_data_field
                    else simple_type_.field_definition.annotation
                )
                field_definitions = (
                    simple_type_.nested_field_info.field_definitions if simple_type_.nested_field_info else None
                )

            constraint_type_name = self._add_to_fn_globals("constraint_type", constraint_type)

            with self._start_block(f"{conditional_} isinstance({source_value_name}, {constraint_type_name}):"):
                if field_definitions:
                    transfer_instance_fn = self._get_or_create_transfer_instance_fn(
                        field_definitions=field_definitions,
                        destination_type=destination_type,
                        nested_as_dict=self.nested_as_dict,
                    )
                    transfer_instance_name = self._add_to_fn_globals("transfer_instance", transfer_instance_fn)
                    self._add_stmt(f"{assignment_target} = {transfer_instance_name}({source_value_name})")
                else:
                    self._add_stmt(f"{assignment_target} = {source_value_name}")

        # special case: simple + one non-simple
        if len(non_simple_types) == 1 and simple_types:
            conditional = "if"
            for simple_type in simple_types:
                _handle_transfer_instance(simple_type, conditional_=conditional)
                conditional = "elif"

            with self._start_block("else:"):
                self._create_transfer_type_data_body(
                    transfer_type=non_simple_types[0],
                    nested_as_dict=False,
                    source_value_name=source_value_name,
                    assignment_target=assignment_target,
                )
            return

        # For unions like Optional[NestedModel], generate isinstance checks for
        # nested types so their fields get transferred.
        # Everything else (e.g. None) falls through to the else branch unchanged.
        conditional = "if"
        for inner_type in simple_types:
            if inner_type.nested_field_info:
                _handle_transfer_instance(inner_type, conditional_=conditional)
                conditional = "elif"
        with self._start_block("else:"):
            self._add_stmt(f"{assignment_target} = {source_value_name}")
