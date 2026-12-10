"""
Put your own Python functions in this file.

To add a function:
1. Write the Python function.
2. Add its description and JSON parameter schema to TOOLS.
3. Add its name to the FUNCTIONS dictionary.

The model sees TOOLS. Python executes the matching function in FUNCTIONS.
"""
import base64
import io
import os
import httpx
import json

from datetime import datetime
import pyautogui


def get_current_time():
    """Return the computer's current local date and time."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def add_numbers(a: float, b: float):
    """Add two numbers together."""
    return {"answer": a + b}


def click(x=None, y=None):
    """Click at a screen position, or at the current mouse position."""
    if x is not None and y is not None:
        pyautogui.click(x=x, y=y)
    elif x is None and y is None:
        pyautogui.click()
    else:
        return "Error: Provide both x and y coordinates."

    return f"Clicked at ({x}, {y})" if x is not None else "Clicked at current mouse position."


def double_click(x=None, y=None):
    """Double-click at a screen position."""
    if x is not None and y is not None:
        pyautogui.doubleClick(x=x, y=y)
    elif x is None and y is None:
        pyautogui.doubleClick()
    else:
        return "Error: Provide both x and y coordinates."

    return "Double-click performed."


def right_click(x=None, y=None):
    """Right-click at a screen position."""
    if x is not None and y is not None:
        pyautogui.rightClick(x=x, y=y)
    elif x is None and y is None:
        pyautogui.rightClick()
    else:
        return "Error: Provide both x and y coordinates."

    return "Right-click performed."


def type_text(text):
    """Type a string of text using the keyboard."""
    pyautogui.write(str(text), interval=0.02)
    return f"Typed: {text}"


def press_key(key):
    """Press a keyboard key once."""
    pyautogui.press(key)
    return f"Pressed key: {key}"


def hotkey(*keys):
    """Press multiple keys simultaneously, such as Ctrl+C."""
    pyautogui.hotkey(*keys)
    return f"Pressed hotkey: {' + '.join(keys)}"


def scroll(amount):
    """Scroll vertically. Positive values scroll up, negative values down."""
    pyautogui.scroll(amount)
    return f"Scrolled {amount}."


def move_mouse(x, y, duration=0.2):
    """Move the mouse to a screen position."""
    pyautogui.moveTo(x, y, duration=duration)
    return f"Moved mouse to ({x}, {y})."


def drag_mouse(x, y, duration=0.5):
    """Drag the mouse from its current position to a screen position."""
    pyautogui.dragTo(x, y, duration=duration)
    return f"Dragged mouse to ({x}, {y})."


def get_resolution():
    """Get screen resolution"""
    return pyautogui.resolution()


def see_screen(query: str = "List all visible UI elements and form fields."):
    """Take a screenshot and ask the vision model to analyze it."""
    width, height = pyautogui.size()
    screenshot = pyautogui.screenshot()

    buffer = io.BytesIO()
    screenshot.save(buffer, format="PNG")
    image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    vision_model = os.getenv("VISION_MODEL", "qwen3-vl:2b-instruct")

    prompt = (
        f"{query}\n"
        "Locate the center of each relevant UI element using normalized coordinates "
        "from 0 to 1000 (where 0,0 is top-left and 1000,1000 is bottom-right).\n"
        'Respond in JSON with this exact structure: '
        '{"description": "short summary", "elements": [{"name": "element label", "x": 500, "y": 500}]}'
    )

    response = httpx.post(
        f"{ollama_url}/api/chat",
        json={
            "model": vision_model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_base64],
                }
            ],
            "format": "json",
            "stream": False,
        },
        timeout=60,
    )
    if response.status_code != 200:
        return f"Vision model error ({response.status_code}): {response.text}"

    raw_reply = response.json()["message"]["content"]

    try:
        data = json.loads(raw_reply)
        lines = [data.get("description", "")]
        for el in data.get("elements", []):
            pixel_x = round((el["x"] / 1000) * width)
            pixel_y = round((el["y"] / 1000) * height)
            lines.append(f"- {el['name']}: ({pixel_x}, {pixel_y})")
        return "\n".join(lines).strip()
    except (json.JSONDecodeError, KeyError, TypeError):
        return raw_reply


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
            "name": "click",
            "description": "Click at screen coordinates. If coordinates are omitted, click at the current mouse position.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer", "description": "Horizontal screen coordinate"},
                    "y": {"type": "integer", "description": "Vertical screen coordinate"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "double_click",
            "description": "Double-click at screen coordinates or at the current mouse position.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "right_click",
            "description": "Right-click at screen coordinates or at the current mouse position.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Type text using the keyboard.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to type"}
                },
                "required": ["text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "press_key",
            "description": "Press a single keyboard key, such as enter, escape, or tab.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"}
                },
                "required": ["key"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "hotkey",
            "description": "Press multiple keyboard keys simultaneously, such as command+c or ctrl+v.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Keys to press simultaneously"
                    }
                },
                "required": ["keys"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Scroll vertically. Positive values scroll up, negative values scroll down.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "integer"}
                },
                "required": ["amount"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "drag_mouse",
            "description": "Drag the mouse to a screen position.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "duration": {"type": "number"}
                },
                "required": ["x", "y"]
            }
        }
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
    {
        "type": "function",
        "function": {
            "name": "see_screen",
            "description": "Capture the current screen and get a description or coordinates of UI elements.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to look for on the screen, e.g. 'Find the coordinates of the Submit button'",
                    }
                },
                "required": [],
            },
        },
    },
]


# This connects the function name the model requests to real Python code.
FUNCTIONS = {
    "get_current_time": lambda arguments: get_current_time(),
    "add_numbers": lambda arguments: add_numbers(**arguments),
    "click": lambda args: click(**args),
    "double_click": lambda args: double_click(**args),
    "right_click": lambda args: right_click(**args),
    "type_text": lambda args: type_text(**args),
    "press_key": lambda args: press_key(**args),
    "hotkey": lambda args: hotkey(*args["keys"]),
    "scroll": lambda args: scroll(**args),
    "drag_mouse": lambda args: drag_mouse(**args),
    "get_resolution": lambda arguments: get_resolution(),
    "see_screen": lambda args: see_screen(**args),
}


def run_function(name: str, arguments: dict):
    if name not in FUNCTIONS:
        raise ValueError(f"Unknown function: {name}")
    return FUNCTIONS[name](arguments)
