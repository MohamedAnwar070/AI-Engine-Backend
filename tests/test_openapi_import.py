"""OpenAPI files become safe, valid HTTP tools."""

import json

import pytest

from app.agent.tools import build_args_schema
from app.core.errors import BadRequestError
from app.integrations.openapi_import import build_tools, parse_spec, preview
from app.schemas import NodeCreate

BASE = "https://api.shop.test/v1"

SHOP = {
    "openapi": "3.0.3",
    "info": {"title": "Shop API", "version": "1.2"},
    "servers": [
        {"url": "/relative"},
        {"url": "https://{region}.shop.test/v1/", "variables": {"region": {"default": "eu"}}},
    ],
    "paths": {
        "/orders": {
            "get": {
                "operationId": "listOrders",
                "summary": "List orders",
                "description": "Newest first.",
                "parameters": [
                    {"name": "customer_id", "in": "query", "required": True, "schema": {"type": "string"}},
                    {
                        "name": "status",
                        "in": "query",
                        "description": "Order state",
                        "schema": {"type": "string", "enum": ["open", "paid"], "default": "open"},
                    },
                    {
                        "name": "limit",
                        "in": "query",
                        "schema": {"type": "integer", "minimum": 1, "maximum": 100},
                    },
                    {"name": "X-Trace", "in": "header", "schema": {"type": "string"}},
                    {"name": "X-Api-Key", "in": "header", "required": True, "schema": {"type": "string"}},
                    {"name": "theme", "in": "cookie", "schema": {"type": "string"}},
                ],
            },
            "post": {
                "operationId": "createOrder",
                "requestBody": {
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewOrder"}}}
                },
            },
        },
        "/orders/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}],
            "get": {},
            "put": {
                "requestBody": {
                    "content": {
                        "application/json": {
                            "schema": {"type": "object", "properties": {"id": {"type": "string"}}}
                        }
                    }
                }
            },
            "delete": {},
        },
    },
    "components": {
        "securitySchemes": {
            "key": {"type": "apiKey", "in": "header", "name": "X-Api-Key"},
            "login": {"type": "http", "scheme": "bearer"},
        },
        "schemas": {
            "Base": {
                "type": "object",
                "required": ["sku"],
                "properties": {"sku": {"type": "string"}, "created": {"type": "string", "readOnly": True}},
            },
            "NewOrder": {
                "allOf": [
                    {"$ref": "#/components/schemas/Base"},
                    {
                        "properties": {
                            "quantity": {"type": "integer"},
                            "lines": {
                                "type": "array",
                                "items": {"type": "object", "properties": {"note": {"type": "string"}}},
                            },
                            "payment": {"oneOf": [{"type": "object"}, {"type": "array"}]},
                        }
                    },
                ]
            },
        },
    },
}


def make(spec, *selected, **options):
    defaults = {
        "base_url": BASE, "auth_header": None, "auth_value": None, "user_bindings": {},
    }
    tools = build_tools(spec, selected=list(selected), **{**defaults, **options})
    for tool in tools:
        NodeCreate(project_api_id="p", **tool)
        build_args_schema(tool)
    return tools


def one_operation(operation, *, path="/things", method="post", **top):
    return {"openapi": "3.1.0", "paths": {path: {method: operation}}, **top}


def json_body(schema):
    return {"requestBody": {"content": {"application/json": {"schema": schema}}}}


def query(name, schema, **extra):
    return {"name": name, "in": "query", "schema": schema, **extra}


def only(spec):
    [operation] = preview(spec)["operations"]
    return operation


# Reading


def test_preview_of_3_0_json():
    result = preview(parse_spec(json.dumps(SHOP)))
    assert (result["title"], result["version"]) == ("Shop API", "1.2")
    assert result["base_urls"] == ["https://eu.shop.test/v1", "/relative"]
    assert result["auth"] == [
        {"name": "key", "type": "apiKey", "location": "header", "header": "X-Api-Key"},
        {"name": "login", "type": "bearer", "location": "header", "header": "Authorization"},
    ]
    operations = {operation["key"]: operation for operation in result["operations"]}
    listing = operations["GET /orders"]
    assert listing["name"] == "listOrders"
    assert listing["description"] == "List orders. Newest first."
    assert listing["supported"] and listing["reason"] is None and not listing["changes_data"]
    assert [item["name"] for item in listing["inputs"]] == [
        "customer_id", "status", "limit", "X-Trace", "X-Api-Key",
    ]
    assert listing["inputs"][1]["description"] == "Order state One of: open, paid. Default: open."
    assert listing["inputs"][2]["description"] == "Range: 1 to 100."
    assert operations["GET /orders/{id}"]["name"] == "get_orders_id"
    assert operations["DELETE /orders/{id}"]["changes_data"]


def test_3_1_yaml():
    spec = parse_spec(
        """
openapi: 3.1.0
info: {title: Notes, version: 2024-01-01}
paths:
  /notes:
    get:
      parameters:
        - {name: q, in: query, schema: {anyOf: [{type: string}, {type: "null"}]}}
        - {name: page, in: query, schema: {type: [integer, "null"], exclusiveMinimum: 0}}
    post:
      requestBody:
        content:
          application/json:
            schema:
              type: object
              required: [on]
              properties:
                on: {type: string, enum: [no, yes]}
                kind: {const: note}
"""
    )
    assert preview(spec)["version"] == "2024-01-01"
    listing, create = make(spec, "GET /notes", "POST /notes")
    assert listing["node_schema"]["inputs"] == {"q": "string", "page": "integer"}
    assert listing["node_schema"]["descriptions"] == {"page": "Minimum: 0 (not included)."}
    assert create["node_schema"]["inputs"] == {"on": "string", "kind": "string"}
    assert create["node_schema"]["descriptions"] == {"on": "One of: no, yes.", "kind": "Always note."}


def test_swagger_2_0():
    spec = {
        "swagger": "2.0",
        "host": "old.test",
        "basePath": "/api",
        "schemes": ["https", "http"],
        "consumes": ["application/json"],
        "securityDefinitions": {"b": {"type": "basic"}, "q": {"type": "apiKey", "in": "query", "name": "k"}},
        "definitions": {"Pet": {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}}},
        "paths": {
            "/pets/{petId}": {
                "post": {
                    "parameters": [
                        {"name": "petId", "in": "path", "required": True, "type": "integer"},
                        {"name": "tags", "in": "query", "type": "array", "items": {"type": "string"}},
                        {"name": "ids", "in": "query", "type": "array", "collectionFormat": "multi"},
                        {"name": "pet", "in": "body", "required": True, "schema": {"$ref": "#/definitions/Pet"}},
                    ]
                },
                "put": {"parameters": [{"name": "photo", "in": "formData", "type": "file"}]},
            }
        },
    }
    spec = parse_spec(json.dumps(spec))
    result = preview(spec)
    assert result["base_urls"] == ["https://old.test/api", "http://old.test/api"]
    assert [(a["type"], a["location"], a["header"]) for a in result["auth"]] == [
        ("basic", "header", "Authorization"), ("apiKey", "query", None),
    ]
    assert "file upload" in result["operations"][1]["reason"]
    [tool] = make(spec, "POST /pets/{petId}")
    assert tool["node_schema"]["inputs"] == {
        "petId": "integer", "tags": "string", "ids": "array", "name": "string",
    }
    assert "separated by commas" in tool["node_schema"]["descriptions"]["tags"]
    assert tool["http_config"]["body_template"] == {"name": "{{name}}"}


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "empty"),
        ("{not json: [", "could not be read"),
        ("just words", "does not look like"),
        ("[1, 2]", "does not look like"),
        ('{"openapi": "4.0.0", "paths": {"/a": {}}}', "not supported"),
        ('{"swagger": "1.2", "paths": {"/a": {}}}', "not supported"),
        ('{"openapi": "3.0.0"}', "no operations"),
        ("[" * 200_000, "could not be read"),
        ("openapi: 3.0.0\npaths: !!python/object/apply:os.getcwd []", "could not be read"),
        ("x" * (5 * 1024 * 1024 + 1), "5 MB"),
        ("openapi: 3.0.0\npaths: &a\n  /x: *a\n", "includes itself"),
    ],
    ids=lambda value: value[:20],  # some texts are too long for a test name
)
def test_bad_files_get_a_clear_error(text, message):
    with pytest.raises(BadRequestError) as caught:
        parse_spec(text)
    assert caught.value.code == "openapi_invalid"
    assert message in caught.value.message


@pytest.mark.parametrize("line", ["a{n}: &a{n} [{refs}]", "a{n}: &a{n} {{<<: [{refs}]}}"])
def test_yaml_alias_bomb_is_refused(line):
    lines = ["openapi: 3.0.0", "a0: &a0 {k: v}"]
    for n in range(1, 12):
        lines.append(line.format(n=n, refs=", ".join([f"*a{n - 1}"] * 9)))
    with pytest.raises(BadRequestError, match="too many times"):
        parse_spec("\n".join(lines))


# Building


def test_query_header_and_auth():
    [tool] = make(
        SHOP, "GET /orders", base_url=BASE + "/",
        auth_header="x-api-key", auth_value="{{env:SHOP_KEY}}",
    )
    config = tool["http_config"]
    assert config["url"] == BASE + "/orders"
    assert config["query_template"] == {
        "customer_id": "{{customer_id}}", "status": "{{status}}", "limit": "{{limit}}",
    }
    assert config["headers"] == {"X-Trace": "{{X_Trace}}", "x-api-key": "{{env:SHOP_KEY}}"}
    assert config["body_template"] == {}
    assert tool["node_schema"]["inputs"] == {
        "customer_id": "string", "status": "string", "limit": "integer", "X_Trace": "string",
    }
    assert tool["node_schema"]["optional"] == ["status", "limit", "X_Trace"]


def test_body_with_ref_and_all_of():
    [tool] = make(SHOP, "POST /orders")
    schema, config = tool["node_schema"], tool["http_config"]
    assert schema["inputs"] == {
        "sku": "string", "quantity": "integer", "lines": "array", "payment": "object",
    }
    assert schema["optional"] == ["quantity", "lines", "payment"]
    assert schema["descriptions"]["lines"] == "Item fields: note (string)."
    assert schema["descriptions"]["payment"] == "Accepts more than one shape."
    assert config["body_mode"] == "json"
    assert config["body_template"] == {name: f"{{{{{name}}}}}" for name in schema["inputs"]}


def test_approval_only_for_changes():
    keys = ["GET /orders", "POST /orders", "DELETE /orders/{id}"]
    assert [tool["requires_approval"] for tool in make(SHOP, *keys)] == [False, True, True]
    assert not any(tool["requires_approval"] for tool in make(SHOP, *keys, approve_changes=False))


def test_bindings_are_hidden_from_the_model():
    [tool] = make(SHOP, "GET /orders", user_bindings={"customer_id": "user.id", "x-trace": "user.email"})
    assert tool["http_config"]["query_template"]["customer_id"] == "{{user.id}}"
    assert tool["http_config"]["headers"]["X-Trace"] == "{{user.email}}"
    for part in ("inputs", "descriptions", "optional"):
        assert not {"customer_id", "X_Trace"} & set(tool["node_schema"][part])


def test_binding_covers_every_location_of_a_name():
    [tool] = make(SHOP, "PUT /orders/{id}", user_bindings={"id": "user.id"})
    assert tool["http_config"]["url"] == BASE + "/orders/{{user.id}}"
    assert tool["http_config"]["body_template"] == {"id": "{{user.id}}"}
    assert tool["node_schema"]["inputs"] == {}


@pytest.mark.parametrize(
    "bindings, message",
    [
        ({"customer_id": "user.password"}, "can only be tied"),
        ({"customer_id": "{{env:SECRET}}"}, "can only be tied"),
        ({"customerId": "user.id"}, "not an input of any chosen"),
    ],
)
def test_bad_bindings(bindings, message):
    with pytest.raises(BadRequestError, match=message):
        make(SHOP, "GET /orders", user_bindings=bindings)


def test_binding_is_refused_when_the_model_could_set_it_in_a_free_body():
    spec = one_operation(
        json_body({"oneOf": [{"properties": {"user": {"type": "string"}}}, {"type": "object"}]}),
        path="/u/{user}",
    )
    assert make(spec, "POST /u/{user}")[0]["http_config"]["body_template"] == "{{body}}"
    with pytest.raises(BadRequestError, match="several shapes"):
        make(spec, "POST /u/{user}", user_bindings={"user": "user.id"})


def test_same_name_in_two_places():
    [tool] = make(SHOP, "PUT /orders/{id}")
    assert tool["node_schema"]["inputs"] == {"id": "integer", "id_body": "string"}
    assert tool["http_config"]["url"].endswith("/orders/{{id}}")
    assert tool["http_config"]["body_template"] == {"id": "{{id_body}}"}


def test_awkward_input_names_stay_distinct_and_usable():
    names = ["a-b", "a.b", "a_b", "2fa", "config", "schema", "_x", "\u540d", "n" * 90, "n" * 91]
    spec = one_operation({"parameters": [query(name, {"type": "string"}) for name in names]}, method="get")
    [tool] = make(spec, "GET /things")
    inputs = list(tool["node_schema"]["inputs"])
    assert len(inputs) == len(names)
    assert max(map(len, inputs)) <= 60
    assert not {"config", "schema"} & set(inputs)
    assert tool["http_config"]["query_template"] == {
        name: f"{{{{{given}}}}}" for name, given in zip(names, inputs)
    }


def test_tool_names_are_valid_and_unique():
    spec = {
        "openapi": "3.0.0",
        "paths": {f"/p{n}": {"get": {"operationId": name}} for n, name in enumerate(
            ["get item", "get-item", "Get_Item", "x" * 80, "x" * 81, "9lives", "\u540d"]
        )},
    }
    names = [operation["name"] for operation in preview(spec)["operations"]]
    assert names[:3] == ["get_item", "get_item_2", "Get_Item_3"]
    assert len({name.lower() for name in names}) == len(names)
    assert all(name.isascii() and name.isidentifier() and len(name) <= 60 for name in names)
    # Choosing fewer operations must not rename them.
    assert make(spec, "GET /p1")[0]["name"] == "get_item_2"


def test_ref_cycles():
    schemas = {
        "Node": {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}},
        "Loop": {"$ref": "#/components/schemas/Loop"},
        "Any": {"anyOf": [{"$ref": "#/components/schemas/Any"}, {"type": "string"}]},
    }
    properties = {name.lower(): {"$ref": f"#/components/schemas/{name}"} for name in schemas}
    spec = one_operation(json_body({"properties": properties}), components={"schemas": schemas})
    [tool] = make(spec, "POST /things")
    assert tool["node_schema"]["inputs"] == {"node": "object", "loop": "string", "any": "object"}


def test_repeated_all_of_is_not_exponential():
    schemas = {"S0": {"properties": {"a": {"type": "string"}}}}
    for n in range(1, 60):
        schemas[f"S{n}"] = {"allOf": [{"$ref": f"#/components/schemas/S{n - 1}"} for _ in range(2)]}
    spec = one_operation(
        json_body({"$ref": "#/components/schemas/S59"}), components={"schemas": schemas}
    )
    assert make(spec, "POST /things")[0]["node_schema"]["inputs"] == {"a": "string"}


@pytest.mark.parametrize(
    "operation, reason",
    [
        ({"requestBody": {"content": {"multipart/form-data": {}}}}, "file upload"),
        ({"requestBody": {"content": {"text/plain": {}}}}, "Only JSON"),
        (json_body({"type": "array", "items": {}}), "not a JSON object"),
        (json_body({"oneOf": [{"type": "string"}, {"type": "array"}]}), "not a JSON object"),
        (json_body({"$ref": "https://evil.test/a.json"}), "another file"),
        (json_body({"$ref": "#/components/nope"}), "missing definition"),
        ({"parameters": [{"name": "s", "in": "cookie", "required": True}]}, "cookie"),
        ({"parameters": [query("f", {"type": "object"}, required=True)]}, "structured value"),
        ({"parameters": [query("{{env:SECRET}}", {"type": "string"})]}, "name that cannot be used"),
        ({"parameters": [{"in": "query"}]}, "no name"),
    ],
)
def test_unsupported_operations(operation, reason):
    spec = one_operation(operation)
    shown = only(spec)
    assert not shown["supported"] and reason in shown["reason"] and shown["inputs"] == []
    with pytest.raises(BadRequestError, match="cannot be used"):
        make(spec, "POST /things")


def test_unsupported_methods():
    assert not only(one_operation({}, method="trace"))["supported"]
    assert "DELETE" in only(one_operation(json_body({"type": "object"}), method="delete"))["reason"]


@pytest.mark.parametrize("path", ["/a/{{env:SECRET}}", "@evil.test/a", "/a/{b", "/a?b=c", "/a b"])
def test_paths_that_could_change_the_request_are_refused(path):
    assert not only(one_operation({}, path=path))["supported"]


def test_optional_structured_query_is_left_out():
    spec = one_operation({"parameters": [query("filter", {"type": "object"})]}, method="get")
    assert make(spec, "GET /things")[0]["http_config"]["query_template"] == {}


def test_choice_of_plain_values_is_text():
    schema = {"anyOf": [{"type": "integer"}, {"type": "string"}]}
    spec = one_operation({"parameters": [query("id", schema)]}, method="get")
    assert only(spec)["inputs"][0]["type"] == "string"


def test_json_variant_sends_its_own_content_type():
    media = {"application/merge-patch+json": {"schema": {"properties": {"a": {"type": "string"}}}}}
    spec = one_operation({"requestBody": {"content": media}}, method="patch")
    [tool] = make(spec, "PATCH /things")
    assert tool["http_config"]["headers"] == {"Content-Type": "application/merge-patch+json"}


def test_descriptions_are_short_plain_text():
    text = "Hi\u200b\n{{env:SECRET}} " + "word " * 500
    spec = one_operation(
        {"summary": text, "parameters": [query("a", {"type": "string", "enum": ["x" * 400]}, description=text)]},
        method="get",
    )
    [tool] = make(spec, "GET /things")
    given = tool["node_schema"]["descriptions"]["a"]
    assert len(tool["description"]) <= 900 and len(given) <= 300
    assert "One of: xxx" in given
    for shown in (tool["description"], given):
        assert "{{" not in shown and "\n" not in shown and "\u200b" not in shown


@pytest.mark.parametrize(
    "options, message",
    [
        ({"base_url": "ftp://a.test"}, "http"),
        ({"base_url": "/relative"}, "http"),
        ({"base_url": "https://a.test/{{env:SECRET}}"}, "curly"),
        ({"base_url": "https://good.test@evil.test"}, "must not contain"),
        ({"base_url": "https://a.test?x=1"}, "must not contain"),
        ({"auth_header": "X-Key"}, "both"),
        ({"auth_header": "X-Key", "auth_value": "a\r\nB: c"}, "single line"),
        ({"auth_header": "X Key", "auth_value": "a"}, "not valid"),
    ],
)
def test_bad_connection_settings(options, message):
    with pytest.raises(BadRequestError, match=message):
        make(SHOP, "GET /orders", **options)


def test_selection_is_checked():
    with pytest.raises(BadRequestError, match="at least one"):
        make(SHOP)
    with pytest.raises(BadRequestError, match="not an operation"):
        make(SHOP, "GET /nope")
    assert len(make(SHOP, "GET /orders", "GET /orders")) == 1


@pytest.mark.parametrize("junk", [None, 7, "x", [], {}, [None], {"a": None}, {"$ref": 3}, [{"$ref": "#/paths"}]])
def test_odd_shapes_never_crash_the_preview(junk):
    operation = {
        "operationId": junk, "summary": junk, "parameters": junk, "requestBody": junk, "description": junk,
    }
    schema = {key: junk for key in (
        "type", "properties", "required", "allOf", "oneOf", "enum", "items", "default", "minimum", "const",
    )}
    for spec in (
        one_operation(operation, info=junk, servers=junk, components=junk),
        one_operation(json_body(schema), components={"securitySchemes": junk}),
        one_operation(json_body({"properties": {"a": schema}})),
        one_operation({"parameters": [query("q", schema)]}),
        {"openapi": "3.0.0", "paths": {"/a": junk}},
        {"swagger": "2.0", "schemes": junk, "host": "h", "basePath": junk, "paths": {"/a": {"get": operation}}},
    ):
        json.dumps(preview(spec))
