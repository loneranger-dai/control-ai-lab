"""Parse language into the supported workcell task."""
import json

from .. import llm_client
from .runner import TASK_STEPS

OBJECTS = ("cube", "cube", "cube", "target_right", "target_right", "target_right")


def preset_plan():
    return {"task": "move_cube_right",
            "steps": [{"action": name, "object": obj} for name, obj in zip(TASK_STEPS, OBJECTS)]}


SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["task", "steps"],
    "properties": {
        "task": {"enum": ["move_cube_right", "unsupported"]},
        "steps": {"type": "array", "maxItems": 6, "items": {
            "type": "object", "additionalProperties": False, "required": ["action", "object"],
            "properties": {"action": {"enum": list(TASK_STEPS)},
                           "object": {"enum": ["cube", "target_right"]}},
        }},
    },
}


def validate_plan(plan):
    if plan != preset_plan():
        raise ValueError("当前场景只允许按预定顺序把方块搬到右侧目标区")
    return plan


def plan_from_instruction(instruction, settings):
    if not 1 <= len(instruction.strip()) <= 400:
        raise ValueError("任务描述须为 1 至 400 个字符")
    plan, timing = llm_client.chat([
        {"role": "system", "content":
            "识别用户是否要求把桌上方块搬到右侧目标区。"
            "如果符合，完整返回这个动作计划：" + json.dumps(preset_plan()) +
            "。其他任务返回 task=unsupported 和空 steps。只返回 JSON。"},
        {"role": "user", "content": instruction},
    ], SCHEMA, settings)
    return validate_plan(plan), timing
