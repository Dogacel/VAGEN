"""Lichess-format chess puzzle loader.

The Lichess puzzle DB CSV (https://database.lichess.org/lichess_db_puzzle.csv.zst,
~432k entries) has columns:

    PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags

Where:
  - FEN: starting position BEFORE the puzzle's first move
  - Moves: space-separated UCI moves, alternating starting with the
    opponent's setup move. The agent should play moves[1], moves[3], ...

Usage:
    pool = PuzzlePool(csv_path="puzzles.csv", min_rating=600, max_rating=1400)
    puzzle = pool.get(seed=42)  # deterministic by seed

If `csv_path` is None or missing, falls back to a small bundled set of
hand-picked easy puzzles so smoke tests run without external data.
"""

import csv
import os
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass
class Puzzle:
    puzzle_id: str
    fen: str            # position BEFORE moves[0]
    moves: List[str]    # full UCI sequence; moves[0] is opponent setup
    rating: int
    themes: List[str]


# Tiny embedded set so smoke tests don't need an external download. All are
# verified mate-in-1 puzzles in Lichess format: FEN is the position BEFORE
# moves[0]; moves[0] is the OPPONENT's setup move; after applying it the
# agent (whoever's turn it is now) plays moves[1] for checkmate.
# Verified by chess.Board logic (see test in vagen/envs/chess/__init__.py).
_BUNDLED_PUZZLES: List[Puzzle] = [
    # Back-rank mate, agent is white. Black plays Kh8, then Ra8#.
    Puzzle("smoke_back_rank_w", "6k1/5ppp/8/8/8/8/4PPPP/R6K b - - 0 1",
           ["g8h8", "a1a8"], 600, ["mate", "mateIn1", "endgame", "backRankMate"]),
    # Same shape, agent is black. White plays Kh1, then Ra1#.
    Puzzle("smoke_back_rank_b", "r5k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
           ["g1h1", "a8a1"], 600, ["mate", "mateIn1", "endgame", "backRankMate"]),
    # K+R basic mate, agent is white.
    Puzzle("smoke_kr_mate_w", "6k1/8/6K1/8/8/8/8/R7 b - - 0 1",
           ["g8h8", "a1a8"], 800, ["mate", "mateIn1", "endgame"]),
    # K+R basic mate, agent is black.
    Puzzle("smoke_kr_mate_b", "r7/8/8/8/8/6k1/8/6K1 w - - 0 1",
           ["g1h1", "a8a1"], 800, ["mate", "mateIn1", "endgame"]),
]


class PuzzlePool:
    def __init__(
        self,
        csv_path: Optional[str] = None,
        min_rating: int = 0,
        max_rating: int = 99999,
        themes_any: Optional[Sequence[str]] = None,
        max_solution_plies: Optional[int] = None,
        max_puzzles: Optional[int] = None,
    ):
        if csv_path and os.path.exists(csv_path):
            self.puzzles = self._load_csv(
                csv_path,
                min_rating=min_rating,
                max_rating=max_rating,
                themes_any=set(themes_any) if themes_any else None,
                max_solution_plies=max_solution_plies,
                max_puzzles=max_puzzles,
            )
        else:
            # Fallback: bundled smoke set, filtered the same way.
            self.puzzles = [
                p for p in _BUNDLED_PUZZLES
                if min_rating <= p.rating <= max_rating
                and (max_solution_plies is None or len(p.moves) <= max_solution_plies)
                and (themes_any is None or any(t in themes_any for t in p.themes))
            ]
            if max_puzzles is not None:
                self.puzzles = self.puzzles[:max_puzzles]
        if not self.puzzles:
            raise RuntimeError(
                f"PuzzlePool has zero puzzles after filtering. "
                f"csv_path={csv_path!r}, min={min_rating}, max={max_rating}, "
                f"themes_any={themes_any}, max_plies={max_solution_plies}"
            )

    @staticmethod
    def _load_csv(
        csv_path: str,
        min_rating: int,
        max_rating: int,
        themes_any: Optional[set],
        max_solution_plies: Optional[int],
        max_puzzles: Optional[int],
    ) -> List[Puzzle]:
        out: List[Puzzle] = []
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    rating = int(row["Rating"])
                except (KeyError, ValueError):
                    continue
                if not (min_rating <= rating <= max_rating):
                    continue
                moves = row["Moves"].split()
                if max_solution_plies is not None and len(moves) > max_solution_plies:
                    continue
                themes = row.get("Themes", "").split()
                if themes_any is not None and not any(t in themes_any for t in themes):
                    continue
                out.append(Puzzle(
                    puzzle_id=row["PuzzleId"],
                    fen=row["FEN"],
                    moves=moves,
                    rating=rating,
                    themes=themes,
                ))
                if max_puzzles is not None and len(out) >= max_puzzles:
                    break
        return out

    def get(self, seed: int) -> Puzzle:
        # Deterministic by seed: random.Random(seed) -> stable shuffle index.
        rng = random.Random(seed)
        return self.puzzles[rng.randrange(len(self.puzzles))]

    def __len__(self) -> int:
        return len(self.puzzles)
