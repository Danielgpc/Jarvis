"""
Put your own Python functions in this file.

To add a function:
1. Write the Python function.
2. Add its description and JSON parameter schema to TOOLS.
3. Add its name to the FUNCTIONS dictionary.

The model sees TOOLS. Python executes the matching function in FUNCTIONS.
"""

from datetime import datetime


def get_current_time():
    """Return the computer's current local date and time."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def add_numbers(a: float, b: float):
    """Add two numbers together."""
    return {"answer": a + b}


# These are the functions Ollama is allowed to request.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current local date and time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_numbers",
            "description": "Add two numbers together.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "First number"},
                    "b": {"type": "number", "description": "Second number"},
                },
                "required": ["a", "b"],
            },
        },
    },
]


# This connects the function name the model requests to real Python code.
FUNCTIONS = {
    "get_current_time": lambda arguments: get_current_time(),
    "add_numbers": lambda arguments: add_numbers(**arguments),
}


def run_function(name: str, arguments: dict):
    if name not in FUNCTIONS:
        raise ValueError(f"Unknown function: {name}")
    return FUNCTIONS[name](arguments)
