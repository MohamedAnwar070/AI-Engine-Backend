"""Turn an OpenAPI file into tools the assistant can call.

Three steps, all pure (nothing is fetched or stored):

1. ``parse_spec`` reads the file and checks that it is OpenAPI.
2. ``preview`` lists the operations so a person can choose some.
3. ``build_tools`` returns one ``NodeCreate`` payload per chosen operation.

The file is untrusted. Its text is only ever used as descriptions, and names
or paths that could smuggle in a ``{{placeholder}}`` are refused, because the
server fills placeholders with secrets and with the signed-in user's details.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
from urllib.parse import unquote, urlsplit

import yaml
from pydantic import BaseModel

from app.core.errors import BadRequestError

MAX_SPEC_BYTES = 5 * 1024 * 1024
MAX_YAML_NODES = 1_000_000
MAX_INPUTS = 200
MAX_URL = 2000
MAX_TOOL_NAME = 60
MAX_INPUT_NAME = 60
MAX_TOOL_DESCRIPTION = 900
MAX_INPUT_DESCRIPTION = 300

USER_FIELDS = ("user.id", "user.token", "user.email", "user.name")

_METHODS = ("get", "head", "post", "put", "patch", "delete", "options", "trace")
_CALLABLE_METHODS = {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"}
_TYPES = {"string", "number", "integer", "boolean", "array", "object"}
_SCALARS = {"string", "number", "integer", "boolean"}
# OpenAPI says the first three are never parameters; the others belong to the
# HTTP client. A person can still bind one of them to a user field.
_CLIENT_HEADERS = {
    "accept", "content-type", "authorization",
    "host", "content-length", "transfer-encoding", "connection",
}
# LangChain passes these to a tool itself, so an input with the same name fails.
_RESERVED_INPUTS = {"self", "config", "run_manager", "callbacks", "args", "kwargs"}

_HEADER_NAME = re.compile(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+")
_MEDIA_TYPE = re.compile(r"[a-z0-9.+*-]+/[a-z0-9.+*-]+")
_PATH_PARAM = re.compile(r"\{([^{}]+)\}")
_SEPARATORS = {"pipeDelimited": "|", "pipes": "|", "spaceDelimited": " ", "ssv": " ", "tsv": "tab"}


# Reading the file


class _SpecLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    """Safe YAML loader that keeps ``no``, ``on`` and dates as plain text.

    OpenAPI uses YAML 1.2, where these are strings. PyYAML follows 1.1 and
    would turn a property called ``on`` into ``True``.
    """


_SpecLoader.yaml_implicit_resolvers = {
    first: [
        (tag, pattern)
        for tag, pattern in resolvers
        if tag != "tag:yaml.org,2002:timestamp"
        and not (tag == "tag:yaml.org,2002:bool" and first in "yYnNoO")
    ]
    for first, resolvers in _SpecLoader.yaml_implicit_resolvers.items()
}


def _invalid(message: str) -> BadRequestError:
    return BadRequestError(message, code="openapi_invalid")


def _expanded_size(root: yaml.Node) -> int:
    """Count nodes as if every alias were written out in full.

    Runs before Python objects are built, because merge keys (``<<``) expand
    aliases while building.
    """
    sizes: Dict[int, int] = {}
    open_nodes: Set[int] = set()
    stack: List[Tuple[yaml.Node, bool]] = [(root, False)]
    while stack:
        node, children_done = stack.pop()
        if isinstance(node, yaml.MappingNode):
            children = [part for pair in node.value for part in pair]
        elif isinstance(node, yaml.SequenceNode):
            children = node.value
        else:
            children = []
        if children_done:
            # Capped, or a long chain of aliases would produce enormous numbers.
            total = 1 + sum(sizes[id(child)] for child in children)
            sizes[id(node)] = min(total, MAX_YAML_NODES + 1)
            open_nodes.discard(id(node))
        elif id(node) in open_nodes:
            raise _invalid("This YAML file contains a section that includes itself.")
        elif id(node) not in sizes:
            open_nodes.add(id(node))
            stack.append((node, True))
            stack.extend((child, False) for child in children if id(child) not in sizes)
    return sizes[id(root)]


def _load_yaml(text: str) -> Any:
    loader = _SpecLoader(text)
    try:
        root = loader.get_single_node()
        if root is None:
            return None
        if _expanded_size(root) > MAX_YAML_NODES:
            raise _invalid(
                "This YAML file repeats its own sections too many times to be read safely."
            )
        return loader.construct_document(root)
    finally:
        loader.dispose()


def parse_spec(text: str) -> Dict[str, Any]:
    """Read OpenAPI 3.0, 3.1 or Swagger 2.0 from JSON or YAML text."""
    if not isinstance(text, str) or not text.strip():
        raise _invalid("The file is empty. Please provide an OpenAPI file in JSON or YAML.")
    if len(text) > MAX_SPEC_BYTES or len(text.encode("utf-8", "replace")) > MAX_SPEC_BYTES:
        raise _invalid("The file is too large. The limit is 5 MB.")

    text = text.lstrip("\ufeff")
    try:
        try:
            spec = json.loads(text)
        except ValueError:
            spec = _load_yaml(text)
    except (yaml.YAMLError, ValueError, RecursionError) as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" The problem is near line {mark.line + 1}." if mark else ""
        raise _invalid(f"The file could not be read as JSON or YAML.{where}") from exc

    if not isinstance(spec, dict) or not ("openapi" in spec or "swagger" in spec):
        raise _invalid(
            "This does not look like an OpenAPI file. "
            'It should start with an "openapi" or "swagger" version.'
        )
    version = str(spec.get("openapi", spec.get("swagger")))
    supported = (
        re.match(r"3\.[01](\.|$)", version) if "openapi" in spec else version in ("2", "2.0")
    )
    if not supported:
        raise _invalid(
            f"OpenAPI version {_clean(version, 20)} is not supported. Please use 3.0, 3.1 or Swagger 2.0."
        )
    if not isinstance(spec.get("paths"), dict) or not spec["paths"]:
        raise _invalid('This OpenAPI file has no operations. Its "paths" section is missing or empty.')
    return spec


# Small helpers for data that may have any shape


def _dict(value: Any) -> Dict[Any, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _clean(value: Any, limit: int) -> str:
    """One line of plain text without invisible characters or placeholders."""
    if value is None or isinstance(value, (dict, list)):
        return ""
    # Far more than any limit used here, so long pages are not processed in full.
    raw = str(value)[:20_000]
    visible = "".join(
        ch if ch.isspace() or unicodedata.category(ch)[0] != "C" else "" for ch in raw
    )
    text = " ".join(visible.split())
    text = re.sub(r"\{{2,}", "{", re.sub(r"\}{2,}", "}", text))
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _show(value: Any) -> str:
    return value[:MAX_INPUT_DESCRIPTION] if isinstance(value, str) else json.dumps(value)


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool))


def _identifier(raw: str, fallback: str) -> str:
    name = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_]", "_", raw)).strip("_") or fallback
    return name if name[0].isalpha() else f"{fallback}_{name}"


def _unique(name: str, taken: Set[str], limit: int) -> str:
    """Shorten and number ``name`` until it is new, ignoring case."""
    candidate, number = name[:limit], 2
    while candidate.lower() in taken:
        suffix = f"_{number}"
        candidate = name[: limit - len(suffix)] + suffix
        number += 1
    taken.add(candidate.lower())
    return candidate


# Understanding operations


class _Unsupported(Exception):
    """The operation cannot become a tool. The message is shown to the user."""


@dataclass
class _Param:
    name: str
    location: str
    type: str
    required: bool
    description: str
    # The input is the entire JSON body, not one property of it.
    whole_body: bool = False


@dataclass
class _Operation:
    key: str
    name: str
    method: str
    path: str
    description: str
    params: List[_Param] = field(default_factory=list)
    content_type: Optional[str] = None
    # Property names a whole-body input lets the model set.
    whole_body_fields: Set[str] = field(default_factory=set)
    reason: Optional[str] = None

    @property
    def changes_data(self) -> bool:
        return self.method not in ("GET", "HEAD")


class _Reader:
    """Reads operations from a parsed spec, following local references only."""

    def __init__(self, spec: Dict[str, Any]) -> None:
        self.spec = spec
        self.is_v2 = "openapi" not in spec
        # Keyed by id. Each schema is stored too, so its id cannot be reused.
        self._flat: Dict[int, Tuple[Any, Dict[str, Any]]] = {}
        self._types: Dict[int, str] = {}

    def _follow(self, ref: Any) -> Any:
        if not isinstance(ref, str) or not ref.startswith("#"):
            raise _Unsupported("It refers to a definition in another file, which is not loaded.")
        target: Any = self.spec
        for part in unquote(ref[1:]).split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(target, dict) and part in target:
                target = target[part]
            elif isinstance(target, list) and part.isdecimal() and int(part) < len(target):
                target = target[int(part)]
            else:
                raise _Unsupported(f"It refers to a missing definition: {_clean(ref, 100)}")
        return target

    def resolve(self, node: Any) -> Dict[str, Any]:
        """Follow ``$ref`` on anything that is not a schema."""
        seen: Set[int] = set()
        while isinstance(node, dict) and "$ref" in node:
            if id(node) in seen:
                raise _Unsupported("It has a definition that refers to itself.")
            seen.add(id(node))
            node = self._follow(node["$ref"])
        return _dict(node)

    def flatten(self, schema: Any) -> Dict[str, Any]:
        """Merge ``$ref`` and ``allOf`` into one level.

        Properties stay unresolved. Each part is visited once, which handles
        cycles and also keeps heavily repeated definitions cheap.
        ``variants`` holds the choices of a real ``oneOf`` or ``anyOf``.
        """
        if id(schema) in self._flat:
            return self._flat[id(schema)][1]
        merged: Dict[str, Any] = {}
        properties: Dict[str, Any] = {}
        required: Set[str] = set()
        variants: List[Any] = []
        queue, seen = [schema], set()
        while queue:
            part = queue.pop()
            if not isinstance(part, dict) or id(part) in seen:
                continue
            seen.add(id(part))
            nested = [self._follow(part["$ref"])] if "$ref" in part else []
            nested += _list(part.get("allOf"))
            for keyword in ("oneOf", "anyOf"):
                choices = [
                    choice
                    for choice in _list(part.get(keyword))
                    if _dict(choice).get("type") not in ("null", ["null"])
                ]
                if len(choices) == 1:  # "this or null" is how 3.1 writes nullable
                    nested += choices
                else:
                    variants += choices
            for name, value in _dict(part.get("properties")).items():
                name = str(name)
                properties[name] = (
                    {"allOf": [properties[name], value]} if name in properties else value
                )
            required.update(str(name) for name in _list(part.get("required")))
            for keyword, value in part.items():
                merged.setdefault(keyword, value)
            queue.extend(reversed(nested))
        merged.update(properties=properties, required=required, variants=variants)
        self._flat[id(schema)] = (schema, merged)
        return merged

    def type_of(self, flat: Dict[str, Any]) -> str:
        if id(flat) not in self._types:
            self._types[id(flat)] = "object"  # the answer if a choice refers back here
            self._types[id(flat)] = self._find_type(flat)
        return self._types[id(flat)]

    def _find_type(self, flat: Dict[str, Any]) -> str:
        declared = flat.get("type")
        options = [item for item in _list(declared) or [declared] if item != "null"]
        for option in (["string"] if "string" in options else options):
            if isinstance(option, str) and option in _TYPES:
                return option
        if flat["properties"] or "additionalProperties" in flat:
            return "object"
        if "items" in flat:
            return "array"
        if flat["variants"]:
            kinds = {self.type_of(self.flatten(choice)) for choice in flat["variants"]}
            # The model could not send text for an input declared as an object.
            return "string" if kinds <= _SCALARS else "object"
        for value in _list(flat.get("enum")) or [flat.get("const")]:
            if isinstance(value, bool):
                return "boolean"
            if isinstance(value, int):
                return "integer"
            if isinstance(value, float):
                return "number"
        return "string"

    def describe(self, text: Any, flat: Dict[str, Any], *extra: str) -> str:
        """Input description: the author's text, then the rules for the value."""
        notes = list(extra)
        items = self.flatten(flat["items"]) if isinstance(flat.get("items"), dict) else None
        if flat["variants"]:
            notes.append("Accepts more than one shape.")
        if _is_scalar(flat.get("const")):
            notes.append(f"Always {_show(flat['const'])}.")
        for label, source in (("One of", flat), ("Each item is one of", items or {})):
            values = [_show(value) for value in _list(source.get("enum"))[:50] if _is_scalar(value)]
            if values:
                notes.append(f"{label}: {', '.join(values)}.")
        if isinstance(flat.get("format"), str):
            notes.append(f"Format: {flat['format']}.")
        if _is_scalar(flat.get("default")):
            notes.append(f"Default: {_show(flat['default'])}.")
        notes += _range_notes(flat)
        for label, source in (("Fields", flat), ("Item fields", items)):
            if source and source["properties"]:
                fields = [
                    f"{name} ({self.type_of(self.flatten(value))}"
                    f"{', required' if name in source['required'] else ''})"
                    for name, value in list(source["properties"].items())[:20]
                ]
                notes.append(f"{label}: {', '.join(fields)}.")
        rules = _clean(" ".join(notes), 200)
        room = MAX_INPUT_DESCRIPTION - len(rules) - 1
        return f"{_clean(text or flat.get('description'), room)} {rules}".strip()

    # Operations

    def operations(self) -> List[_Operation]:
        found: List[_Operation] = []
        taken: Set[str] = set()
        for path, item, method, raw in self._raw_operations():
            name = _identifier(_clean(raw.get("operationId"), 200) or f"{method}_{path}", "call")
            key = f"{method.upper()} {path}"
            summary = _clean(raw.get("summary"), MAX_TOOL_DESCRIPTION).rstrip(".")
            details = _clean(raw.get("description"), MAX_TOOL_DESCRIPTION)
            if summary and not details.startswith(summary):
                details = f"{summary}. {details}"
            operation = _Operation(
                key=key,
                name=_unique(name, taken, MAX_TOOL_NAME),
                method=method.upper(),
                path=path,
                description=_clean(details, MAX_TOOL_DESCRIPTION) or _clean(key, MAX_TOOL_DESCRIPTION),
            )
            try:
                self._read(operation, item, raw)
            except _Unsupported as exc:
                operation.params = []
                operation.reason = str(exc)
            found.append(operation)
        return found

    def _raw_operations(self) -> Iterator[Tuple[str, Dict[str, Any], str, Dict[str, Any]]]:
        for path, item in self.spec["paths"].items():
            if str(path).startswith("x-"):
                continue
            try:
                item = self.resolve(item)
            except _Unsupported:
                continue  # without the definition its methods are not known
            for method in _METHODS:
                if isinstance(item.get(method), dict):
                    yield str(path), item, method, item[method]

    def _read(self, operation: _Operation, item: Dict[str, Any], raw: Dict[str, Any]) -> None:
        if operation.method not in _CALLABLE_METHODS:
            raise _Unsupported(f"{operation.method} requests are not supported.")
        path = operation.path
        fixed_text = _PATH_PARAM.sub("", path)
        # A path without the first slash could change the host of the base URL.
        if not path.startswith("/") or re.search(r"[{}?#\\\s\x00-\x1f]", fixed_text):
            raise _Unsupported("Its path is not written in a way that can be called.")

        declared: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for entry in _list(item.get("parameters")) + _list(raw.get("parameters")):
            param = self.resolve(entry)
            name, location = param.get("name"), param.get("in")
            if name is None or not isinstance(location, str):
                raise _Unsupported("One of its parameters has no name or location.")
            name = str(name)
            # An operation replaces a parameter that its path also declares.
            declared[(location, name.lower() if location == "header" else name)] = param

        path_names = list(dict.fromkeys(_PATH_PARAM.findall(path)))
        for name in path_names:
            param = declared.get(("path", name), {"name": name, "schema": {"type": "string"}})
            operation.params.append(self._path_or_query(param, "path"))
        for location in ("query", "header"):
            for (found_in, _), param in declared.items():
                if found_in == location:
                    read = self._path_or_query(param, location)
                    if read:
                        operation.params.append(read)
        if any(
            param.get("required") is True
            for (location, name), param in declared.items()
            if location == "cookie" or (location, name) == ("header", "cookie")
        ):
            raise _Unsupported("It needs a cookie, which is not supported.")

        self._read_body(operation, raw, declared)
        if len(operation.params) > MAX_INPUTS:
            raise _Unsupported(f"It has more than {MAX_INPUTS} inputs.")
        if any("{{" in param.name or "}}" in param.name for param in operation.params):
            raise _Unsupported("One of its inputs has a name that cannot be used.")

    def _path_or_query(self, param: Dict[str, Any], location: str) -> Optional[_Param]:
        """Read a path, query or header parameter. None when it can be left out."""
        name = str(param["name"])
        required = location == "path" or param.get("required") is True
        if location == "header":
            if name.lower() == "cookie":
                return None
            if not _HEADER_NAME.fullmatch(name):
                raise _Unsupported("One of its headers has a name that is not valid.")

        notes: List[str] = []
        if self.is_v2:
            flat = self.flatten(param)
            style = param.get("collectionFormat", "csv")
            repeated = style == "multi"
        else:
            flat = self.flatten(param.get("schema"))
            style = param.get("style", "form" if location == "query" else "simple")
            repeated = style == "form" and param.get("explode") is not False
        kind = self.type_of(flat)
        if not self.is_v2 and "content" in param:
            kind = "string"
            notes.append("Send as JSON text.")
        elif kind == "object":
            if required:
                raise _Unsupported(f"It needs a structured value in the {location}.")
            return None
        elif kind == "array" and not (location == "query" and repeated):
            kind = "string"
            separator = _SEPARATORS.get(str(style), ",")
            shown = {",": "commas", "|": "the | sign", " ": "spaces", "tab": "tabs"}[separator]
            notes.append(f"A list separated by {shown}.")
        return _Param(name, location, kind, required, self.describe(param.get("description"), flat, *notes))

    def _read_body(
        self, operation: _Operation, raw: Dict[str, Any], declared: Dict[Tuple[str, str], Dict[str, Any]]
    ) -> None:
        if self.is_v2:
            forms = [param for (location, _), param in declared.items() if location == "formData"]
            if any(param.get("type") == "file" for param in forms):
                raise _Unsupported("It needs a file upload, which is not supported.")
            if forms:
                raise _Unsupported("It sends form data. Only JSON is supported.")
            body = next((param for (location, _), param in declared.items() if location == "body"), None)
            if body is None:
                return
            consumes = _list(raw.get("consumes", self.spec.get("consumes"))) or ["application/json"]
            content = {str(kind): {"schema": body.get("schema")} for kind in consumes}
        else:
            body = self.resolve(raw.get("requestBody"))
            content = _dict(body.get("content"))
            if not content:
                return
        if not operation.changes_data:
            if body.get("required") is True:
                raise _Unsupported(f"It needs a body in a {operation.method} request.")
            return
        # The HTTP runtime sends no body with DELETE. Leaving the body out could
        # delete more than was asked for, so the operation is refused instead.
        if operation.method == "DELETE":
            raise _Unsupported("It needs a body in a DELETE request.")

        operation.content_type, media = _json_media(content)
        flat = self.flatten(_dict(media).get("schema"))
        properties, required = dict(flat["properties"]), flat["required"]
        choices = [self.flatten(choice) for choice in flat["variants"]]
        is_open = "type" not in flat and not properties and not choices
        if not is_open and self.type_of(flat) != "object" or (
            choices and all(self.type_of(choice) != "object" for choice in choices)
        ):
            raise _Unsupported("Its body is not a JSON object.")

        choice_properties: Dict[str, Any] = {}
        for choice in choices:
            choice_properties.update(choice["properties"])
        if not properties and flat.get("additionalProperties") is not False:
            operation.whole_body_fields = set(choice_properties)
            description = self.describe(body.get("description"), flat, "The whole JSON body.")
            operation.params.append(_Param("body", "body", "object", True, description, whole_body=True))
            return
        if len(properties) + len(choice_properties) > MAX_INPUTS:
            raise _Unsupported(f"It has more than {MAX_INPUTS} inputs.")
        # Fields that only some choices use are offered, never demanded.
        for name, schema in {**choice_properties, **properties}.items():
            prop = self.flatten(schema)
            if prop.get("readOnly") is True:
                continue
            description = self.describe(None, prop)
            operation.params.append(
                _Param(name, "body", self.type_of(prop), name in required, description)
            )


def _range_notes(flat: Dict[str, Any]) -> List[str]:
    def limit(inclusive: str, exclusive: str) -> Optional[str]:
        value, strict = flat.get(inclusive), flat.get(exclusive)
        # 3.0 writes a flag next to the limit, 3.1 writes the limit itself.
        if isinstance(strict, (int, float)) and not isinstance(strict, bool):
            return f"{strict} (not included)"
        if not _is_scalar(value):
            return None
        return f"{_show(value)} (not included)" if strict is True else _show(value)

    low = limit("minimum", "exclusiveMinimum")
    high = limit("maximum", "exclusiveMaximum")
    if low and high:
        return [f"Range: {low} to {high}."]
    if low:
        return [f"Minimum: {low}."]
    return [f"Maximum: {high}."] if high else []


def _json_media(content: Dict[Any, Any]) -> Tuple[Optional[str], Any]:
    """Pick the JSON body. The type is returned only when it must be sent."""
    kinds = {str(kind).split(";")[0].strip().lower(): media for kind, media in content.items()}
    for kind in ("application/json", "*/*", "application/*"):
        if kind in kinds:
            return None, kinds[kind]
    for kind, media in kinds.items():
        if kind.endswith("+json") and _MEDIA_TYPE.fullmatch(kind):
            return kind, media
    if any(kind.startswith(("multipart/", "application/octet-stream", "image/")) for kind in kinds):
        raise _Unsupported("It needs a file upload, which is not supported.")
    raise _Unsupported(f"Its body is {_clean(next(iter(kinds)), 60)}. Only JSON is supported.")


# Preview


def _base_urls(spec: Dict[str, Any]) -> List[str]:
    """Addresses from the file. A relative one is kept so a person can finish it."""
    urls: List[str] = []
    if "openapi" in spec:
        for server in _list(spec.get("servers")):
            url = _dict(server).get("url")
            if not isinstance(url, str):
                continue
            for name, variable in _dict(server.get("variables")).items():
                default = _dict(variable).get("default")
                if default is not None:
                    url = url.replace(f"{{{name}}}", str(default))
            urls.append(url.strip().rstrip("/"))
    elif spec.get("host"):
        base_path = str(spec.get("basePath") or "").strip("/")
        for scheme in _list(spec.get("schemes")) or ["https"]:
            if scheme in ("http", "https"):
                urls.append(f"{scheme}://{spec['host']}/{base_path}".rstrip("/"))
    urls = list(dict.fromkeys(url for url in urls if url))
    return sorted(urls, key=lambda url: not url.lower().startswith(("http://", "https://")))


def _auth_schemes(reader: _Reader) -> List[Dict[str, Any]]:
    if reader.is_v2:
        schemes = _dict(reader.spec.get("securityDefinitions"))
    else:
        schemes = _dict(_dict(reader.spec.get("components")).get("securitySchemes"))
    found = []
    for name, raw in schemes.items():
        try:
            scheme = reader.resolve(raw)
        except _Unsupported:
            continue
        kind = _clean(scheme.get("type"), 40)
        location, header = "header", "Authorization"
        if kind == "apiKey":
            location = _clean(scheme.get("in"), 20)
            header = _clean(scheme.get("name"), 100) if location == "header" else None
        elif kind == "http":
            kind = _clean(scheme.get("scheme"), 40).lower()
        found.append({"name": _clean(name, 100), "type": kind, "location": location, "header": header})
    return found


def preview(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Describe the API so a person can choose operations and bindings.

    Input names are the API's own names, which is what ``user_bindings`` takes.
    """
    reader = _Reader(spec)
    info = _dict(spec.get("info"))
    return {
        "title": _clean(info.get("title"), 200) or "Untitled API",
        "version": _clean(info.get("version"), 50),
        "base_urls": _base_urls(spec),
        "auth": _auth_schemes(reader),
        "operations": [
            {
                "key": operation.key,
                "name": operation.name,
                "method": operation.method,
                "path": operation.path,
                "description": operation.description,
                "inputs": [
                    {
                        "name": param.name,
                        "type": param.type,
                        "required": param.required,
                        "location": param.location,
                        "description": param.description,
                    }
                    for param in operation.params
                    if not _is_client_header(param)
                ],
                "changes_data": operation.changes_data,
                "supported": operation.reason is None,
                "reason": operation.reason,
            }
            for operation in reader.operations()
        ],
    }


# Building tools


def _is_client_header(param: _Param) -> bool:
    return param.location == "header" and param.name.lower() in _CLIENT_HEADERS


def _check_base_url(base_url: str) -> str:
    url = (base_url or "").strip().rstrip("/")
    try:
        parts = urlsplit(url)
        valid = parts.scheme in ("http", "https") and bool(parts.hostname)
        parts.port  # raises ValueError when the port is not a number
    except ValueError:
        valid = False
    if not valid or re.search(r"[\s\\\x00-\x1f]", url):
        raise _invalid("The base URL must be a full address starting with http:// or https://.")
    if "{" in url or "}" in url:
        raise _invalid("The base URL still has a part in curly brackets. Please fill it in.")
    if parts.query or parts.fragment or "@" in parts.netloc:
        raise _invalid("The base URL must not contain a sign-in, a question mark or a # sign.")
    return url


def _check_auth(header: Optional[str], value: Optional[str]) -> Dict[str, str]:
    if not header and not value:
        return {}
    if not header or not value:
        raise _invalid("Please give both the sign-in header name and its value, or neither.")
    if not _HEADER_NAME.fullmatch(header):
        raise _invalid("The sign-in header name is not valid.")
    if re.search(r"[\r\n\x00]", value):
        raise _invalid("The sign-in header value must be a single line.")
    return {header: value}


def _input_name(param: _Param, taken: Set[str]) -> str:
    name = _identifier(param.name, "input")
    # Tool arguments become a Pydantic model, so its attribute names clash too.
    if name in _RESERVED_INPUTS or hasattr(BaseModel, name):
        name = f"{name}_value"
    if name[:MAX_INPUT_NAME].lower() in taken:
        name = f"{name[:MAX_INPUT_NAME - 7]}_{param.location}"
    return _unique(name, taken, MAX_INPUT_NAME)


def _binding_for(param: _Param, bindings: Dict[str, str]) -> Optional[str]:
    """The API name in ``bindings`` that covers this parameter, if any."""
    if param.whole_body:
        return None
    if param.location == "header":
        return next((name for name in bindings if name.lower() == param.name.lower()), None)
    return param.name if param.name in bindings else None


def _build_tool(
    operation: _Operation,
    *,
    base_url: str,
    auth: Dict[str, str],
    bindings: Dict[str, str],
    used_bindings: Set[str],
    approve_changes: bool,
) -> Dict[str, Any]:
    leaked = sorted(operation.whole_body_fields & bindings.keys())
    if leaked:
        raise _invalid(
            f'"{leaked[0]}" cannot be tied to the signed-in user in {operation.key}, '
            "because its body can take several shapes. Please leave this operation out."
        )
    inputs: Dict[str, str] = {}
    descriptions: Dict[str, str] = {}
    optional: List[str] = []
    taken: Set[str] = set()
    path_values: Dict[str, str] = {}
    query: Dict[str, Any] = {}
    headers: Dict[str, str] = {}
    # Never None: without a template the executor sends every input as the body.
    body: Any = {}
    auth_headers = {name.lower() for name in auth}

    for param in operation.params:
        bound = _binding_for(param, bindings)
        if bound:
            used_bindings.add(bound)
        if param.location == "header" and param.name.lower() in auth_headers:
            continue
        if bound:
            placeholder = f"{{{{{bindings[bound]}}}}}"
        elif _is_client_header(param):
            continue
        else:
            name = _input_name(param, taken)
            placeholder = f"{{{{{name}}}}}"
            inputs[name] = param.type
            if param.description:
                descriptions[name] = param.description
            if not param.required:
                optional.append(name)

        if param.location == "path":
            path_values[param.name] = placeholder
        elif param.location == "query":
            query[param.name] = placeholder
        elif param.location == "header":
            headers[param.name] = placeholder
        elif param.whole_body:
            body = placeholder
        else:
            body[param.name] = placeholder

    if operation.content_type and "content-type" not in auth_headers:
        headers["Content-Type"] = operation.content_type
    url = base_url + _PATH_PARAM.sub(lambda match: path_values[match.group(1)], operation.path)
    if len(url) > MAX_URL:
        raise _invalid(f"The address of {_clean(operation.key, 100)} is too long.")
    return {
        "name": operation.name,
        "description": operation.description,
        "node_schema": {
            "inputs": inputs,
            "outputs": {},
            "descriptions": descriptions,
            "optional": optional,
        },
        "runtime": "http",
        "tool_code": "",
        "http_config": {
            "method": operation.method,
            "url": url,
            "headers": {**headers, **auth},
            "query_template": query,
            "body_template": body,
            "body_mode": "json",
        },
        "is_root": False,
        "dependencies": [],
        "requires_approval": approve_changes and operation.changes_data,
    }


def build_tools(
    spec: Dict[str, Any],
    *,
    selected: List[str],
    base_url: str,
    auth_header: Optional[str],
    auth_value: Optional[str],
    user_bindings: Dict[str, str],
    approve_changes: bool = True,
) -> List[Dict[str, Any]]:
    """``NodeCreate`` payloads (without ``project_api_id``) for chosen operations.

    A name in ``user_bindings`` is locked to the signed-in user wherever it is
    a path, query, header or top-level body parameter. The model never sees it.
    """
    base_url = _check_base_url(base_url)
    auth = _check_auth((auth_header or "").strip(), auth_value)
    for name, value in user_bindings.items():
        if value not in USER_FIELDS:
            raise _invalid(
                f'"{_clean(name, 100)}" can only be tied to one of: {", ".join(USER_FIELDS)}.'
            )
    if not selected:
        raise _invalid("Please choose at least one operation.")

    operations = {operation.key: operation for operation in _Reader(spec).operations()}
    used_bindings: Set[str] = set()
    tools = []
    for key in dict.fromkeys(selected):
        operation = operations.get(key)
        if operation is None:
            raise _invalid(f'"{_clean(key, 200)}" is not an operation in this file.')
        if operation.reason:
            raise _invalid(f"{_clean(key, 200)} cannot be used. {operation.reason}")
        tools.append(
            _build_tool(
                operation,
                base_url=base_url,
                auth=auth,
                bindings=user_bindings,
                used_bindings=used_bindings,
                approve_changes=approve_changes,
            )
        )
    # A misspelled binding would leave the model in charge of whose data it reads.
    unused = [name for name in user_bindings if name not in used_bindings]
    if unused:
        raise _invalid(
            f'"{_clean(unused[0], 100)}" is not an input of any chosen operation, '
            "so it cannot be tied to the signed-in user."
        )
    return tools
