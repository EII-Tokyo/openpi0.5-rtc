"""Optional episode conditioning shared by dataset prompts and robot inference."""

from numbers import Integral
from typing import Literal
import re

INFERENCE_SETTINGS_KEY = "aloha_inference_settings"
INFERENCE_UPDATES_CHANNEL = "aloha_inference_settings_updates"
METADATA_KEYS = ("operator", "rating", "rating_is_valid", "camera_low_position")
CameraHighType = Literal["realsense", "gopro"]
CAMERA_HIGH_TEXT = {"realsense": "RealSense", "gopro": "GoPro"}
CAMERA_LOW_TEXT = {"front": "Near side of the workbench", "rear": "Far side of the workbench"}
_CAMERA_SUFFIX = re.compile(r"(?:, |\n)Camera low: (front|rear|[Nn]ear side of the workbench|[Ff]ar side of the workbench);?$")


def camera_low_prompt(prompt: str, camera_low_position=None) -> str:
    """Use explicit repo/inference metadata; empty repo sentinel removes stale task suffixes."""
    suffix = _CAMERA_SUFFIX.search(prompt)
    task = prompt[:suffix.start()] if suffix else prompt
    if camera_low_position is None:
        if suffix is None:
            return task
        label = suffix.group(1)
        position_text = CAMERA_LOW_TEXT.get(label, label.capitalize())
    elif camera_low_position == "":
        return task
    else:
        if not isinstance(camera_low_position, str) or camera_low_position not in CAMERA_LOW_TEXT:
            raise ValueError("Camera low position must be front or rear")
        position_text = CAMERA_LOW_TEXT[camera_low_position]
    return f"{task}\nCamera low: {position_text}"


def _scalar(value):
    if hasattr(value, "item") and not isinstance(value, str):
        value = value.item()
    return value


def camera_high_metadata_line(camera_high_type):
    """Render an explicit camera family without inferring it from a missing value."""
    value = _scalar(camera_high_type)
    if value is None or value == "":
        return ""
    if not isinstance(value, str) or value not in CAMERA_HIGH_TEXT:
        raise ValueError("Camera high type must be realsense or gopro")
    return f"\nCamera high: {CAMERA_HIGH_TEXT[value]}"


def normalize_prompt_metadata(operator=None, rating=None, rating_is_valid=None, camera_low_position=None) -> dict:
    result = {}
    camera_low_position = _scalar(camera_low_position)
    if camera_low_position is not None and camera_low_position != "":
        if not isinstance(camera_low_position, str) or camera_low_position not in CAMERA_LOW_TEXT:
            raise ValueError("Camera low position must be front or rear")
        result["camera_low_position"] = camera_low_position
    operator = _scalar(operator)
    if operator is not None:
        if not isinstance(operator, str):
            raise ValueError("Operator must be a string")
        operator = " ".join(operator.split())
        if operator:
            result["operator"] = operator
    rating = _scalar(rating)
    valid = _scalar(rating_is_valid)
    if valid is False or rating is None:
        return result
    if not isinstance(rating, bool) and isinstance(rating, Integral) and rating == 0 and valid is not True:
        return result  # Legacy reader's sentinel for an unrated episode.
    if isinstance(rating, bool) or not isinstance(rating, Integral) or not 1 <= rating <= 5:
        raise ValueError("Rating must be an integer from 1 to 5")
    result["rating"] = int(rating)
    return result


def prompt_metadata_suffix(operator=None, rating=None, rating_is_valid=None) -> str:
    fields = normalize_prompt_metadata(operator, rating, rating_is_valid)
    if fields.get("operator") == "真机":
        fields["operator"] = "Real Robot"
    return "".join(f"\n{key.title()}: {value}" for key, value in fields.items())
