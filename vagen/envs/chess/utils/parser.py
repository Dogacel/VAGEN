"""Parse the LLM response and extract a candidate UCI move.

Strict format we instruct the agent to use:
    <think>...</think><answer>e2e4</answer>

Two-tier parser:

  Tier A (strict): full `<think>X</think><answer>Y</answer>` pattern.
    -> format_correct=True (gets format_reward)

  Tier B (lenient): just `<answer>Y</answer>` somewhere in the response.
    -> format_correct=False (NO format_reward), but action is still
       extracted so legal/match/mate rewards apply when the move is valid.
       The free-form prose before <answer> is captured as think_content
       for the viewer.

  Tier C (none): no usable answer tag.
    -> format_correct=False, action empty (illegal-move penalty).

This keeps the format incentive (strict tag pair earns reward) while not
discarding legitimate moves from chat models that skip <think> — Qwen3
non-thinking, gpt-4o-mini under low-token budgets, etc.
"""

import re
from typing import Dict

_STRICT = re.compile(r"<think>(.*?)</think>\s*<answer>(.*?)</answer>", re.DOTALL)
_ANSWER_ONLY = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def parse_chess_response(response: str) -> Dict:
    """Extract think/action from the model's response. Tier A (strict) /
    B (answer-only) / C (none) — see the module docstring for semantics."""
    strict = _STRICT.search(response)
    if strict:
        think_content = strict.group(1).strip()
        action_content = strict.group(2).strip()
        return {
            "llm_raw_response": response,
            "llm_response": f"<think>{think_content}</think><answer>{action_content}</answer>",
            "think_content": think_content,
            "action_content": action_content,
            "format_correct": True,
        }

    answer = _ANSWER_ONLY.search(response)
    if answer:
        action_content = answer.group(1).strip()
        # Best-effort: anything before the <answer> tag is treated as the
        # agent's reasoning so it shows up in the viewer's think section.
        prose = response[: response.find("<answer>")].strip()
        return {
            "llm_raw_response": response,
            "llm_response": f"<think>{prose}</think><answer>{action_content}</answer>",
            "think_content": prose,
            "action_content": action_content,
            "format_correct": False,  # missing <think> => no format_reward
        }

    return {
        "llm_raw_response": response,
        "llm_response": "<think></think><answer></answer>",
        "think_content": "",
        "action_content": "",
        "format_correct": False,
    }
