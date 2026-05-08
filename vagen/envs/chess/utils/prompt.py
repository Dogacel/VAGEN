"""System / observation prompt templates for the Chess environment.

Format mirrors Sokoban's `free_think` style: the agent emits
`<think>...</think><answer>UCI_MOVE</answer>` per turn.
"""


def system_prompt() -> str:
    return """You are solving chess puzzles.

You will be shown a chess position. Find the best move for the side to move.

Move format: UCI (Universal Chess Interface). A UCI move is the source
square followed by the destination square, e.g. e2e4 (pawn from e2 to e4),
g1f3 (knight from g1 to f3). For pawn promotions, append the promoted
piece letter: e7e8q for queen, e7e8n for knight, e7e8r for rook, e7e8b
for bishop.

Each turn, output exactly one legal UCI move. After your move, the
opponent moves automatically and you will be shown the new position and
asked for your next move.
"""


def init_observation_template(board_str: str, side_to_move: str, image_placeholder: str) -> str:
    return f"""[Initial Position]
Side to move: {side_to_move}
Board (FEN-decoded grid below; image is the same position):
{board_str}
{image_placeholder}

Find the best move. Reply in the exact format:
<think>...</think><answer>UCI_MOVE</answer>
"""


def action_template(
    last_agent_move: str,
    last_opponent_move: str,
    board_str: str,
    side_to_move: str,
    image_placeholder_after_opponent: str,
) -> str:
    return f"""You played: {last_agent_move}

Opponent replied: {last_opponent_move}
Current board (after opponent's move):
{image_placeholder_after_opponent}

Current board (your turn now):
{board_str}
Side to move: {side_to_move}

Find the best move. Reply in the exact format:
<think>...</think><answer>UCI_MOVE</answer>
"""


def action_template_no_reply(
    last_agent_move: str,
    reason: str,
    board_str: str,
    side_to_move: str,
    image_placeholder: str,
) -> str:
    if reason == "illegal":
        body = f"""Your last response was illegal: {last_agent_move}
The board did not change. Try again with a legal UCI move."""
    else:
        body = f"""You played: {last_agent_move}
The episode has ended after your move."""
    return f"""{body}

Current board:
{image_placeholder}
{board_str}
Side to move: {side_to_move}

Reply in the exact format:
<think>...</think><answer>UCI_MOVE</answer>
"""


def format_prompt(add_example: bool = True) -> str:
    base = """Reply with exactly one line in this format:
<think>brief reasoning</think><answer>UCI_MOVE</answer>"""
    if not add_example:
        return base
    return base + """

Example:
<think>The knight on f6 is attacked by the bishop. I can capture the bishop on c4 first.</think><answer>e6c4</answer>
"""
