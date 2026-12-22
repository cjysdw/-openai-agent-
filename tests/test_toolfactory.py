import json
import unittest
from tool import ToolParameter, ToolRegistry
from tool import _FunctionTool, tool
from tool import ToolResponse, ToolStatus


class ToolFactoryTests(unittest.TestCase):
    def test_tool_decorator_without_parentheses(self):
        @tool
        def add(a: int, b: int = 1):
            """Add two integers."""
            return a + b

        self.assertIsInstance(add, _FunctionTool)
        self.assertEqual(add.name, "add")
        self.assertEqual(add.description, "Add two integers.")
        self.assertEqual(add.run({"a": 2}).text, "3")

    def test_tool_decorator_with_parentheses(self):
        @tool()
        def multiply(a: int, b: int = 2):
            """Multiply two integers."""
            return a * b

        self.assertIsInstance(multiply, _FunctionTool)
        self.assertEqual(multiply.run({"a": 2}).text, "4")

    def test_tool_decorator_with_custom_metadata(self):
        @tool(name="custom_add", description="Custom add tool")
        def add(a: int):
            """Default description."""
            return a + 1

        self.assertEqual(add.name, "custom_add")
        self.assertEqual(add.description, "Custom add tool")

    def test_invalid_explicit_and_fallback_names(self):
        def sample(value: str):
            """Sample tool."""
            return value

        for name in ("bad name", "invalid.name", "x" * 65):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    _FunctionTool(sample, name=name)

        sample.__name__ = "bad name"
        with self.assertRaises(ValueError):
            _FunctionTool(sample)

    def test_non_callable_decorator_target_is_rejected(self):
        with self.assertRaises(TypeError):
            tool(123)

    def test_scalar_parameter_schema(self):
        @tool
        def add(a: int, b: int = 1, enabled: bool = False):
            """Scalar parameters."""
            return a + b

        parameters = {parameter.name: parameter for parameter in add.get_parameters()}
        self.assertEqual(parameters["a"].type, "integer")
        self.assertTrue(parameters["a"].required)
        self.assertIsNone(parameters["a"].default)
        self.assertEqual(parameters["b"].type, "integer")
        self.assertFalse(parameters["b"].required)
        self.assertEqual(parameters["b"].default, 1)
        self.assertEqual(parameters["enabled"].type, "boolean")

        schema = add.to_openai_schema()
        function_schema = schema["function"]
        self.assertEqual(function_schema["name"], "add")
        self.assertEqual(
            function_schema["parameters"]["required"],
            ["a"],
        )
        self.assertEqual(
            function_schema["parameters"]["properties"]["a"]["type"],
            "integer",
        )

    def test_list_parameter_schema(self):
        @tool
        def process(values: list[int], nested: list[list[str]]):
            """List parameters."""
            return values

        parameters = {parameter.name: parameter for parameter in process.get_parameters()}
        self.assertEqual(
            parameters["values"].json_schema,
            {"type": "array", "items": {"type": "integer"}},
        )
        self.assertEqual(
            parameters["nested"].json_schema,
            {
                "type": "array",
                "items": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
        )

    def test_dict_parameter_schema(self):
        @tool
        def process(
            metadata: dict,
            scores: dict[str, int],
            rows: dict[str, list[bool]],
        ):
            """Dictionary parameters."""
            return metadata

        parameters = {parameter.name: parameter for parameter in process.get_parameters()}
        self.assertIsNone(parameters["metadata"].json_schema)
        self.assertEqual(
            parameters["scores"].json_schema,
            {
                "type": "object",
                "additionalProperties": {"type": "integer"},
            },
        )
        self.assertEqual(
            parameters["rows"].json_schema,
            {
                "type": "object",
                "additionalProperties": {
                    "type": "array",
                    "items": {"type": "boolean"},
                },
            },
        )

    def test_invalid_dict_key_is_rejected(self):
        def sample(values: dict[int, str]):
            """Invalid dictionary key."""
            return values

        with self.assertRaises(ValueError):
            _FunctionTool(sample)

    def test_registry_executes_decorated_tool(self):
        @tool
        def add(a: int, b: int = 1):
            """Add two integers."""
            return a + b

        registry = ToolRegistry()
        registry.register(add)

        response = registry.execute("add", {"a": 2})
        self.assertEqual(response.status, ToolStatus.SUCCESS)
        self.assertEqual(response.text, "3")
        self.assertEqual(response.data, {"result": 3})

    def test_registry_rejects_invalid_arguments(self):
        @tool
        def add(a: int, b: int = 1):
            """Add two integers."""
            return a + b

        registry = ToolRegistry()
        registry.register(add)

        cases = (
            {},
            {"a": "2"},
            {"a": 2, "unknown": 1},
        )
        for arguments in cases:
            with self.subTest(arguments=arguments):
                response = registry.execute("add", arguments)
                self.assertEqual(response.status, ToolStatus.ERROR)
                self.assertEqual(response.error_info["code"], "INVALID_ARGUMENTS")

    def test_tool_exception_is_normalized(self):
        @tool
        def fail():
            """Always fail."""
            raise RuntimeError("boom")

        registry = ToolRegistry()
        registry.register(fail)

        response = registry.execute("fail", {})
        self.assertEqual(response.status, ToolStatus.ERROR)
        self.assertEqual(response.error_info["code"], "TOOL_EXCEPTION")
        self.assertIn("boom", response.text)

    def test_result_normalization(self):
        @tool
        def return_dict():
            """Return a dictionary."""
            return {"value": 3}

        @tool
        def return_list():
            """Return a list."""
            return [1, 2, 3]

        @tool
        def return_none():
            """Return None."""
            return None

        dict_response = return_dict.run({})
        self.assertEqual(json.loads(dict_response.text), {"value": 3})
        self.assertEqual(dict_response.data, {"value": 3})

        list_response = return_list.run({})
        self.assertEqual(json.loads(list_response.text), [1, 2, 3])
        self.assertEqual(list_response.data, {"result": [1, 2, 3]})

        none_response = return_none.run({})
        self.assertEqual(none_response.status, ToolStatus.SUCCESS)
        self.assertEqual(none_response.text, "")

    def test_unserializable_result_is_rejected(self):
        @tool
        def return_object():
            """Return an unsupported object."""
            return object()

        response = return_object.run({})
        self.assertEqual(response.status, ToolStatus.ERROR)
        self.assertEqual(response.error_info["code"], "INVALID_RESULT")

    def test_existing_tool_response_is_preserved(self):
        @tool
        def custom_response():
            """Return a custom response."""
            return ToolResponse.error(code="CUSTOM", message="custom error")

        response = custom_response.run({})
        self.assertEqual(response.status, ToolStatus.ERROR)
        self.assertEqual(response.error_info["code"], "CUSTOM")

    def test_sync_run_rejects_async_function(self):
        async def async_function(value: int):
            return value

        async_tool = _FunctionTool(async_function)
        response = async_tool.run({"value": 1})

        self.assertEqual(response.status, ToolStatus.ERROR)
        self.assertEqual(response.error_info["code"], "UNSUPPORTED_ASYNC")

    def test_explicit_empty_params_disable_inferred_parameters(self):
        @tool
        def add(a: int, b: int = 1):
            """Add two integers."""
            return a + b

        tool_without_params = _FunctionTool(add.func, params=[])
        self.assertEqual(tool_without_params.get_parameters(), [])

    def test_custom_params_are_copied(self):
        @tool
        def identity(value: str):
            """Return the input."""
            return value

        custom_params = [
            ToolParameter(
                name="text",
                type="string",
                description="Input text",
            )
        ]
        custom_tool = _FunctionTool(identity.func, params=custom_params)
        custom_params.clear()

        self.assertEqual(len(custom_tool.get_parameters()), 1)
        self.assertEqual(custom_tool.get_parameters()[0].name, "text")


if __name__ == "__main__":
    unittest.main()
