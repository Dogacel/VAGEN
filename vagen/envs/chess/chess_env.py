"""Chess puzzle environment for VAGEN.

Task source: Lichess-format chess puzzles (see utils/puzzles.py). Each puzzle
provides a starting FEN plus a UCI move sequence; ``moves[0]`` is the
opponent's setup move, then the agent plays from ``moves[1]`` onward. The
agent's color is whatever color is to move after the setup move is applied.

Reward
------
Per-step (paid each agent turn):

  + ``format_reward``        response was well-formed
  + ``legal_move_reward``    parsed move was legal
  - ``illegal_move_penalty`` move was illegal (board does NOT advance)

Terminal (paid once when the episode ends):

  ± ``mate_bonus``                           agent delivered / was mated
  ± ``advantage_bonus_max · clip(cp/scale)`` linear-in-cp; non-mate terminals only
  + ``solution_match_bonus · matched_steps`` how many of the puzzle's expected
                                             moves the agent actually played

Engine cp is also computed for state tracking (``last_eval_cp``) but never
fed back into per-step reward — only the discrete terminal bucket.
"""

from __future__ import annotations

import asyncio
import dataclasses
import io
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.engine
import chess.svg
from PIL import Image

from vagen.envs.chess.utils.parser import parse_chess_response
from vagen.envs.chess.utils.prompt import (
    action_template,
    action_template_no_reply,
    format_prompt,
    init_observation_template,
    system_prompt,
)
from vagen.envs.chess.utils.puzzles import Puzzle, PuzzlePool
from vagen.envs.gym_image_env import GymImageEnv

logger = logging.getLogger(__name__)


# Module-level pool cache so 32 Ray workers parsing the same CSV don't each
# re-load 432k rows. Keyed by (csv_path, filter args) tuple.
_POOL_CACHE: Dict[tuple, PuzzlePool] = {}


def _get_pool(
    csv_path: Optional[str],
    min_rating: int,
    max_rating: int,
    themes_any: Optional[Tuple[str, ...]],
    max_solution_plies: Optional[int],
    max_puzzles: Optional[int],
) -> PuzzlePool:
    key = (csv_path, min_rating, max_rating, themes_any, max_solution_plies, max_puzzles)
    if key not in _POOL_CACHE:
        _POOL_CACHE[key] = PuzzlePool(
            csv_path=csv_path,
            min_rating=min_rating,
            max_rating=max_rating,
            themes_any=list(themes_any) if themes_any else None,
            max_solution_plies=max_solution_plies,
            max_puzzles=max_puzzles,
        )
    return _POOL_CACHE[key]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class ChessEnvConfig:
    """Configuration for the chess puzzle environment."""

    # ----- puzzle source -----
    puzzles_csv: Optional[str] = None
    # Explicit opt-in to fall back to the 4-puzzle bundled set when
    # ``puzzles_csv`` is unset/missing. Off by default to prevent accidental
    # smoke runs in evals.
    allow_bundled_smoke_set: bool = False
    min_rating: int = 0
    max_rating: int = 1500
    themes_any: Optional[List[str]] = None
    max_solution_plies: Optional[int] = 6
    max_puzzles: Optional[int] = None

    # ----- engine -----
    stockfish_path: str = "/usr/games/stockfish"
    engine_depth: int = 8
    engine_time_limit_s: float = 0.05

    # ----- episode -----
    max_plies: int = 12
    render_mode: str = "vision"  # "vision" | "text"
    image_placeholder: str = "<image>"
    # Emit two images per step (post-agent + post-opponent) instead of one.
    # Off by default because verl's PPO agent_loop re-decodes input_ids with
    # skip_special_tokens=True (stripping image-patch markers) and then
    # re-runs the processor — get_rope_index then sees mismatched counts
    # between input_ids' image blocks and the freshly-computed image_grid_thw.
    # Safe to turn ON for standalone evaluation (vagen.evaluate.run_eval) —
    # that pipeline doesn't re-tokenize like verl does.
    multi_image_per_step: bool = False

    # ----- reward -----
    format_reward: float = 0.05               # per-step
    legal_move_reward: float = 0.1            # per-step
    illegal_move_penalty: float = -0.5        # per-step
    solution_match_bonus: float = 0.5         # terminal × matched_solution_steps
    mate_bonus: float = 2.0                   # terminal ±
    advantage_bonus_max: float = 1.0          # terminal ±, only on non-mate end
    advantage_scale_cp: int = 300             # cp at which |advantage_bonus|=max


# ---------------------------------------------------------------------------
# Per-step record
# ---------------------------------------------------------------------------
@dataclass
class _StepOutcome:
    """
    What happened during a single agent step. Used by reward + info builders.
    """

    parsed: Dict[str, Any] = field(default_factory=dict)
    move_legal: bool = False
    move_matches_solution: bool = False
    agent_delivered_mate: bool = False
    agent_was_mated: bool = False
    hit_max_plies: bool = False
    game_over_no_mate: bool = False  # stalemate / draw / 50-move / insufficient material

    @property
    def is_terminal(self) -> bool:
        """
        An agent move ends the episode if anyone got mated, the game ended
        for any other rule reason (stalemate / 50-move / insufficient), or
        we hit the ply cap.
        """
        return (
            self.agent_delivered_mate
            or self.agent_was_mated
            or self.game_over_no_mate
            or self.hit_max_plies
        )



# ---------------------------------------------------------------------------
# Env
# ---------------------------------------------------------------------------
class Chess(GymImageEnv):
    """Chess puzzle environment with engine-evaluated terminal rewards."""

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(env_config)
        self.config = self._build_config(env_config)
        self._guard_puzzle_source()
        self.pool = self._build_pool()

        # Episode state — reset() reinitializes these.
        self.board: Optional[chess.Board] = None
        self.puzzle: Optional[Puzzle] = None
        self.agent_color: Optional[bool] = None  # True = white
        self.solution_idx: int = 1
        self.plies_played: int = 0
        self.matched_solution_steps: int = 0
        self.total_reward: float = 0.0
        self.last_agent_move_uci: str = ""
        self.last_opponent_move_uci: str = ""
        self.last_eval_cp: Optional[int] = None
        self._post_agent_image: Optional[Image.Image] = None

        # Engine subprocess (lazy).
        self._engine: Optional[chess.engine.UciProtocol] = None
        self._engine_lock = asyncio.Lock()

        # Per-step render hints, set by step() and read by _render_obs_vision.
        self._opponent_moved_this_step: bool = False
        self._last_step_was_illegal: bool = False

    @staticmethod
    def _build_config(env_config: Dict[str, Any]) -> ChessEnvConfig:
        """Filter the raw env_config to dataclass fields, drop legacy keys."""
        valid_keys = {f.name for f in dataclasses.fields(ChessEnvConfig)}
        cfg_kwargs = {k: v for k, v in env_config.items() if k in valid_keys}
        return ChessEnvConfig(**cfg_kwargs)

    def _guard_puzzle_source(self) -> None:
        """Refuse to silently fall back to the 4-puzzle bundled smoke set."""
        csv_path = self.config.puzzles_csv
        csv_present = bool(csv_path) and os.path.exists(csv_path)
        if csv_present or self.config.allow_bundled_smoke_set:
            return
        raise RuntimeError(
            f"Chess env: puzzles_csv is {csv_path!r} (missing or unset) and "
            f"allow_bundled_smoke_set=False. Refusing to fall back to the "
            f"4-puzzle bundled smoke set silently. Either point puzzles_csv "
            f"at the Lichess CSV (download with `curl -L "
            f"https://database.lichess.org/lichess_db_puzzle.csv.zst | zstd "
            f"-d > datasets/puzzles.csv`), or pass "
            f"allow_bundled_smoke_set=True if you really want the bundled "
            f"smoke set (only useful for harness debugging)."
        )

    def _build_pool(self) -> PuzzlePool:
        return _get_pool(
            csv_path=self.config.puzzles_csv,
            min_rating=self.config.min_rating,
            max_rating=self.config.max_rating,
            themes_any=tuple(self.config.themes_any) if self.config.themes_any else None,
            max_solution_plies=self.config.max_solution_plies,
            max_puzzles=self.config.max_puzzles,
        )

    # ------------------------------------------------------------------
    # GymBaseEnv API
    # ------------------------------------------------------------------
    async def system_prompt(self) -> Dict[str, Any]:
        return {"obs_str": system_prompt() + "\n" + format_prompt(add_example=True)}

    async def reset(self, seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        self.puzzle = self.pool.get(seed)
        self.board = chess.Board(self.puzzle.fen)
        self._apply_setup_move()

        self.agent_color = self.board.turn
        self.solution_idx = 1
        self.plies_played = 0
        self.matched_solution_steps = 0
        self.total_reward = 0.0
        self.last_agent_move_uci = ""
        self.last_opponent_move_uci = ""
        self.last_eval_cp = await self._eval_cp_for_agent()
        self._post_agent_image = None

        info = {
            "puzzle_id": self.puzzle.puzzle_id,
            "puzzle_rating": self.puzzle.rating,
            "agent_color": "white" if self.agent_color else "black",
        }
        return self._render_obs(init=True), info

    async def step(self, action_str: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        outcome = await self._advance_one_step(action_str)
        done = outcome.is_terminal

        reward = self._per_step_reward(outcome)
        if done:
            reward += await self._terminal_reward(outcome)
        self.total_reward += reward

        info = self._build_info(outcome)
        return self._render_obs(init=False), reward, done, info

    async def close(self) -> None:
        if self._engine is None:
            return
        try:
            await self._engine.quit()
        except Exception:
            pass
        self._engine = None

    # ------------------------------------------------------------------
    # Step decomposition
    # ------------------------------------------------------------------
    async def _advance_one_step(self, action_str: str) -> _StepOutcome:
        """Apply the agent's move (if legal) plus any opponent reply.

        Pure orchestration: parses the response, mutates ``self.board`` and
        the episode-state counters, and returns a flat ``_StepOutcome`` for
        the reward/info builders.
        """
        parsed = parse_chess_response(action_str)
        self._post_agent_image = None
        # Reset per-step render flags. _render_obs_vision branches on these
        # to decide whether to emit one image (no opponent reply) or two
        # (post-agent + post-opponent).
        self._opponent_moved_this_step = False
        self._last_step_was_illegal = False
        outcome = _StepOutcome(parsed=parsed)

        agent_move = self._parse_move(parsed["action_content"]) if parsed["action_content"] else None
        if agent_move is None or agent_move not in self.board.legal_moves:
            self._record_illegal_attempt(parsed)
            self._last_step_was_illegal = True
        else:
            self._apply_legal_agent_move(agent_move, outcome)
            if not (outcome.agent_delivered_mate or outcome.game_over_no_mate):
                await self._play_opponent_reply(outcome)
                self._opponent_moved_this_step = True

        outcome.hit_max_plies = self.plies_played >= self.config.max_plies
        return outcome

    def _record_illegal_attempt(self, parsed: Dict[str, Any]) -> None:
        """Bookkeeping for an illegal move: don't push, but consume a ply."""
        self.last_agent_move_uci = parsed["action_content"] or "<none>"
        self.last_opponent_move_uci = "<skipped: illegal agent move>"
        self.plies_played += 1

    def _apply_legal_agent_move(self, move: chess.Move, outcome: _StepOutcome) -> None:
        outcome.move_legal = True
        self.last_agent_move_uci = move.uci()

        # Track puzzle-solution match (paid at terminal, not now).
        if self.solution_idx < len(self.puzzle.moves):
            if move.uci() == self.puzzle.moves[self.solution_idx]:
                outcome.move_matches_solution = True
                self.matched_solution_steps += 1

        self.board.push(move)
        self.plies_played += 1
        self.solution_idx += 1
        if self.config.render_mode == "vision":
            self._post_agent_image = self._render_image()

        if self.board.is_checkmate():
            outcome.agent_delivered_mate = True
        elif self.board.is_game_over():
            outcome.game_over_no_mate = True

    async def _play_opponent_reply(self, outcome: _StepOutcome) -> None:
        opponent_move = await self._opponent_move()
        self.board.push(opponent_move)
        self.last_opponent_move_uci = opponent_move.uci()
        self.solution_idx += 1
        self.plies_played += 1
        if self.board.is_checkmate():
            outcome.agent_was_mated = True
        elif self.board.is_game_over():
            outcome.game_over_no_mate = True

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------
    def _per_step_reward(self, outcome: _StepOutcome) -> float:
        """Reward paid every step: format + legality only."""
        r = self.config.format_reward if outcome.parsed["format_correct"] else 0.0
        r += self.config.legal_move_reward if outcome.move_legal else self.config.illegal_move_penalty
        return r

    async def _terminal_reward(self, outcome: _StepOutcome) -> float:
        """Reward paid once when the episode ends. No mid-episode shaping."""
        r = 0.0
        mate_resolved = outcome.agent_delivered_mate or outcome.agent_was_mated
        if outcome.agent_delivered_mate:
            r += self.config.mate_bonus
        elif outcome.agent_was_mated:
            r -= self.config.mate_bonus

        # Scaled advantage bucket only on non-mate terminations. Linear in
        # final cp, clipped to ±max — single payout, not a delta in disguise.
        if not mate_resolved and self.config.advantage_bonus_max != 0:
            final_cp = await self._eval_cp_for_agent()
            if final_cp is not None:
                scale = max(1, self.config.advantage_scale_cp)
                signed = max(-1.0, min(1.0, final_cp / scale))
                r += self.config.advantage_bonus_max * signed

        # Solution-match bonus: scaled by matched plies, paid once.
        if self.matched_solution_steps > 0:
            r += self.config.solution_match_bonus * self.matched_solution_steps
        return r

    # ------------------------------------------------------------------
    # Info dict
    # ------------------------------------------------------------------
    def _build_info(self, outcome: _StepOutcome) -> Dict[str, Any]:
        info: Dict[str, Any] = dict(outcome.parsed)
        success = outcome.agent_delivered_mate or self._puzzle_completed()
        info["metrics"] = {
            "turn_metrics": {
                "action_is_valid": outcome.parsed["format_correct"],
                "move_is_legal": outcome.move_legal,
                "move_matches_solution": outcome.move_matches_solution,
            },
            "traj_metrics": {
                "success": success,
                "matched_solution_steps": self.matched_solution_steps,
                "plies_played": self.plies_played,
            },
        }
        info["success"] = success
        return info

    def _puzzle_completed(self) -> bool:
        """A puzzle counts as solved only when the agent played EVERY one of
        its expected moves correctly — partial matches don't count.

        Lichess puzzle convention: ``moves[0]`` is the opponent's setup, then
        moves alternate. Agent plays moves[1], moves[3], ... — that's
        ``len(moves) // 2`` moves total. We mark the puzzle solved when
        ``matched_solution_steps`` equals that count. (Checkmate delivered
        by the agent is handled separately by ``agent_delivered_mate``.)
        """
        expected_agent_moves = len(self.puzzle.moves) // 2
        if expected_agent_moves <= 0:
            return False
        return self.matched_solution_steps == expected_agent_moves

    # ------------------------------------------------------------------
    # Move parsing & opponent
    # ------------------------------------------------------------------
    def _apply_setup_move(self) -> None:
        try:
            setup = chess.Move.from_uci(self.puzzle.moves[0])
            assert setup in self.board.legal_moves, "puzzle setup move illegal"
            self.board.push(setup)
        except Exception as e:
            raise RuntimeError(
                f"Puzzle {self.puzzle.puzzle_id} has invalid setup move "
                f"{self.puzzle.moves[0]!r}: {e}"
            ) from e

    def _parse_move(self, text: str) -> Optional[chess.Move]:
        text = text.strip().split()[0] if text.strip() else ""
        if not text:
            return None
        # UCI is what we ask for; SAN is a courtesy fallback.
        try:
            return chess.Move.from_uci(text)
        except ValueError:
            pass
        try:
            return self.board.parse_san(text)
        except (ValueError, chess.IllegalMoveError, chess.InvalidMoveError, chess.AmbiguousMoveError):
            return None

    async def _opponent_move(self) -> chess.Move:
        """Use the puzzle's encoded reply if we're still on-script, else engine."""
        if self.solution_idx < len(self.puzzle.moves):
            try:
                mv = chess.Move.from_uci(self.puzzle.moves[self.solution_idx])
                if mv in self.board.legal_moves:
                    return mv
            except ValueError:
                pass
        return await self._engine_best_move()

    # ------------------------------------------------------------------
    # Stockfish helpers
    # ------------------------------------------------------------------
    async def _engine_best_move(self) -> chess.Move:
        await self._ensure_engine()
        async with self._engine_lock:
            result = await self._engine.play(self.board, self._engine_limit())
        return result.move

    async def _eval_cp_for_agent(self) -> Optional[int]:
        """Centipawn eval from the agent's POV. Positive = agent winning."""
        await self._ensure_engine()
        try:
            async with self._engine_lock:
                info = await self._engine.analyse(self.board, self._engine_limit())
        except chess.engine.EngineError as e:
            logger.warning("engine eval failed: %s", e)
            return None
        score = info.get("score")
        if score is None:
            return None
        score_pov = score.white() if self.agent_color else score.black()
        if score_pov.is_mate():
            mate = score_pov.mate()
            return 100000 if mate is not None and mate > 0 else -100000
        return score_pov.score()

    def _engine_limit(self) -> chess.engine.Limit:
        return chess.engine.Limit(
            depth=self.config.engine_depth,
            time=self.config.engine_time_limit_s,
        )

    async def _ensure_engine(self) -> None:
        # Native-async UciProtocol: spawns the stockfish subprocess on the
        # *current* event loop. We avoid SimpleEngine.popen_uci because it
        # creates its own background loop via asyncio.run(), which races
        # with uvloop's subprocess spawning when many Ray workers init
        # concurrently (RuntimeError: "Racing with another loop to spawn").
        if self._engine is not None:
            return
        if not os.path.exists(self.config.stockfish_path):
            raise FileNotFoundError(
                f"stockfish binary not found at {self.config.stockfish_path}. "
                f"Install with `apt-get install -y stockfish` or set "
                f"env_config.stockfish_path."
            )
        _transport, self._engine = await chess.engine.popen_uci(self.config.stockfish_path)
        del _transport  # transport closes when engine.quit()

    # ------------------------------------------------------------------
    # Observation rendering
    # ------------------------------------------------------------------
    def _render_obs(self, init: bool) -> Dict[str, Any]:
        if self.config.render_mode == "vision":
            return self._render_obs_vision(init)
        return self._render_obs_text(init)

    def _render_obs_text(self, init: bool) -> Dict[str, Any]:
        side, board_text = self._board_meta()
        if init:
            obs_str = init_observation_template(
                board_str=board_text, side_to_move=side, image_placeholder="",
            )
        elif self._opponent_moved_this_step:
            obs_str = action_template(
                last_agent_move=self.last_agent_move_uci,
                last_opponent_move=self.last_opponent_move_uci,
                board_str=board_text,
                side_to_move=side,
                image_placeholder_after_opponent="",
            )
        else:
            obs_str = action_template_no_reply(
                last_agent_move=self.last_agent_move_uci,
                reason="illegal" if self._last_step_was_illegal else "terminal",
                board_str=board_text,
                side_to_move=side,
                image_placeholder="",
            )
        return {"obs_str": obs_str}

    def _render_obs_vision(self, init: bool) -> Dict[str, Any]:
        side, board_text = self._board_meta()
        ph = self.config.image_placeholder
        if init:
            return {
                "obs_str": init_observation_template(
                    board_str=board_text, side_to_move=side, image_placeholder=ph,
                ),
                "multi_modal_input": {ph: [self._render_image()]},
            }
        if not self._opponent_moved_this_step:
            # No opponent reply (illegal agent move or terminal): always one
            # image — the current board, which equals the post-agent state.
            single = self._post_agent_image or self._render_image()
            return {
                "obs_str": action_template_no_reply(
                    last_agent_move=self.last_agent_move_uci,
                    reason="illegal" if self._last_step_was_illegal else "terminal",
                    board_str=board_text,
                    side_to_move=side,
                    image_placeholder=ph,
                ),
                "multi_modal_input": {ph: [single]},
            }
        # Normal step (opponent replied). Default: one image (post-opp = your
        # turn now). With multi_image_per_step=True (eval-only — see config
        # docstring), emit two images so the viewer can show post-agent +
        # post-opponent separately.
        if self.config.multi_image_per_step:
            post_opp = self._render_image()
            post_agent = self._post_agent_image or post_opp
            return {
                "obs_str": action_template(
                    last_agent_move=self.last_agent_move_uci,
                    last_opponent_move=self.last_opponent_move_uci,
                    board_str=board_text,
                    side_to_move=side,
                    image_placeholder_after_opponent=ph,
                ),
                "multi_modal_input": {ph: [post_agent, post_opp]},
            }
        return {
            "obs_str": action_template(
                last_agent_move=self.last_agent_move_uci,
                last_opponent_move=self.last_opponent_move_uci,
                board_str=board_text,
                side_to_move=side,
                image_placeholder_after_opponent=ph,
            ),
            "multi_modal_input": {ph: [self._render_image()]},
        }

    def _board_meta(self) -> Tuple[str, str]:
        side = "white" if self.board.turn else "black"
        return side, str(self.board)  # python-chess gives an 8x8 ASCII grid

    def _render_image(self) -> Image.Image:
        # Lazy-import cairosvg so non-vision configs (and CI without libcairo)
        # don't pay the import cost.
        import cairosvg  # noqa: PLC0415  (intentional lazy import)
        last_move = self.board.move_stack[-1] if self.board.move_stack else None
        check_sq = self.board.king(self.board.turn) if self.board.is_check() else None
        svg = chess.svg.board(self.board, lastmove=last_move, check=check_sq, size=384)
        png = cairosvg.svg2png(bytestring=svg.encode("utf-8"))
        return Image.open(io.BytesIO(png)).convert("RGB")


# ----------------------------------------------------------------------
# Local interactive test
#   python -m vagen.envs.chess.chess_env --render_mode=vision --save_path=./chess_test
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import fire

    async def main_async(
        render_mode: str = "vision",
        save_path: str = "./chess_test",
        seed: int = 0,
    ) -> None:
        env = Chess({"render_mode": render_mode, "allow_bundled_smoke_set": True})
        print((await env.system_prompt())["obs_str"])
        os.makedirs(save_path, exist_ok=True)

        obs, info = await env.reset(seed=seed)
        print("=== puzzle:", info)
        print(obs["obs_str"])
        if "multi_modal_input" in obs:
            obs["multi_modal_input"]["<image>"][0].save(os.path.join(save_path, "step_0.png"))

        step_i = 0
        while True:
            step_i += 1
            try:
                ans = input("UCI move (or 'quit'): ").strip()
            except EOFError:
                break
            if ans == "quit":
                break
            wrapped = f"<think>manual</think><answer>{ans}</answer>"
            obs, reward, done, _ = await env.step(wrapped)
            if "multi_modal_input" in obs:
                for j, img in enumerate(obs["multi_modal_input"]["<image>"]):
                    img.save(os.path.join(save_path, f"step_{step_i}_{j + 1}.png"))
            print(f"reward={reward:+.3f} done={done}")
            print(obs["obs_str"])
            if done:
                break
        print(f"Total reward: {env.total_reward:.3f}")
        await env.close()

    def main(**kw: Any) -> None:
        asyncio.run(main_async(**kw))

    fire.Fire(main)
