"""
Put your own Python functions in this file.

To add a function:
1. Write the Python function.
2. Add its description and JSON parameter schema to TOOLS.
3. Add its name to the FUNCTIONS dictionary.

The model sees TOOLS. Python executes the matching function in FUNCTIONS.
"""

from datetime import datetime
import pyautogui


def get_current_time():
    """Return the computer's current local date and time."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def add_numbers(a: float, b: float):
    """Add two numbers together."""
    return {"answer": a + b}


def move_mouse(x: int, y: int):
    """Move mouse to x an y positions on screen"""
    pyautogui.moveTo(x, y)
    return f"Moved mouse to x:{x} and y:{y}"


def get_resolution():
    """Get screen resolution"""
    return pyautogui.resolution()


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
    {
        "type": "function",
        "function": {
            "name": "move_mouse",
            "description": "Move the mouse to x and y positions in pixels",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "Move the mouse to the x postion"},
                    "y": {"type": "number", "description": "Move the mouse to the y postion"},
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_resolution",
            "description": "Get the current screen resolution",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
]


# This connects the function name the model requests to real Python code.
FUNCTIONS = {
    "get_current_time": lambda arguments: get_current_time(),
    "add_numbers": lambda arguments: add_numbers(**arguments),
    "move_mouse": lambda arguments: move_mouse(**arguments),
    "get_resolution": lambda arguments: get_resolution()
}


def run_function(name: str, arguments: dict):
    if name not in FUNCTIONS:
        raise ValueError(f"Unknown function: {name}")
    return FUNCTIONS[name](arguments)
