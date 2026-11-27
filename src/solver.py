from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import Optional

from src.vision import DetectedPiece

FULL_MASK = (1 << 64) - 1
COL_0_MASK = 0x0101010101010101
COL_7_MASK = 0x8080808080808080
NOT_COL_7 = (~COL_7_MASK) & FULL_MASK
NOT_COL_67 = (~(COL_7_MASK | (COL_7_MASK >> 1))) & FULL_MASK
LEFT_4_COLS = 0x0F0F0F0F0F0F0F0F
ROW_0_MASK = 0x00000000000000FF
ROW_7_MASK = 0xFF00000000000000

ROW_MASKS = tuple(0xFF << (r * 8) for r in range(8))
COL_MASKS = tuple(0x0101010101010101 << c for c in range(8))

_DLL_PATH = Path(__file__).with_name("solver_core.dll")
_CPP_LIB: Optional[ctypes.CDLL] = None


def _load_cpp_solver() -> Optional[ctypes.CDLL]:
    global _CPP_LIB
    if _CPP_LIB is not None:
        return _CPP_LIB
    if not _DLL_PATH.exists():
        return None
    try:
        lib = ctypes.CDLL(str(_DLL_PATH.resolve()))
        lib.solve_turn_cpp.argtypes = [
            ctypes.c_uint64, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ]
        lib.solve_turn_cpp.restype = ctypes.c_int
        _CPP_LIB = lib
        return _CPP_LIB
    except Exception:
        return None


@dataclass(frozen=True)
class PlannedMove:
    step_order: int
    piece: DetectedPiece
    anchor_row: int
    anchor_col: int
    placement_mask: int
    cells: tuple[tuple[int, int], ...]
    lines_cleared: int
    board_after: int


@dataclass(frozen=True)
class TurnPlan:
    source_board: int
    moves: tuple[PlannedMove, ...]
    total_lines_cleared: int
    estimated_points: int
    heuristic_score: float
    solve_time_ms: float
    keeps_streak: bool = False
    next_round_ready_pct: int = 0
    order_score_pct: int = 0
    combo_turn_idx: int = 0
    strategy_mode: str = "ACUMULAR (0/3)"
    dos_list: tuple[str, ...] = ()
    donts_list: tuple[str, ...] = ()


def _base_mask_and_cells(matrix: tuple[tuple[int, ...], ...]) -> tuple[int, list[tuple[int, int]]]:
    base_mask = 0
    rel: list[tuple[int, int]] = []
    for r, row in enumerate(matrix):
        for c, val in enumerate(row):
            if val:
                base_mask |= 1 << (r * 8 + c)
                rel.append((r, c))
    return base_mask, rel


def _build_placements(matrix: tuple[tuple[int, ...], ...]) -> list[tuple[int, int, int, tuple[tuple[int, int], ...]]]:
    rows = len(matrix)
    cols = len(matrix[0]) if rows > 0 else 0
    if rows == 0 or cols == 0 or rows > 8 or cols > 8:
        return []
    _, rel = _base_mask_and_cells(matrix)
    if not rel:
        return []
    out: list[tuple[int, int, int, tuple[tuple[int, int], ...]]] = []
    for ar in range(8 - rows + 1):
        for ac in range(8 - cols + 1):
            mask = 0
            cells: list[tuple[int, int]] = []
            for dr, dc in rel:
                rr, cc = ar + dr, ac + dc
                mask |= 1 << (rr * 8 + cc)
                cells.append((rr, cc))
            out.append((ar, ac, mask, tuple(cells)))
    return out


def apply_move_bitboard(board: int, placement_mask: int) -> tuple[int, int]:
    nb = board | placement_mask
    clear = 0
    lines = 0
    for rm in ROW_MASKS:
        if (nb & rm) == rm:
            clear |= rm
            lines += 1
    for cm in COL_MASKS:
        if (nb & cm) == cm:
            clear |= cm
            lines += 1
    if clear:
        nb &= ~clear
    return nb & FULL_MASK, lines


def _single_move_clear_points(lines: int) -> int:
    return 0 if lines <= 0 else (100 * (lines * (lines + 1)) // 2)


def _mode_label(turns_without_clear: int) -> str:
    t = max(0, min(2, turns_without_clear))
    return "ACUMULAR (0/3)" if t == 0 else ("PREPARAR (1/3)" if t == 1 else "RESCATE (2/3)")


def _order_and_holes_fast(board: int) -> tuple[int, int, int]:
    empty = (~board) & FULL_MASK
    left_blk = ((board << 1) | COL_0_MASK) & FULL_MASK
    right_blk = ((board >> 1) | COL_7_MASK) & FULL_MASK
    up_blk = ((board << 8) | ROW_0_MASK) & FULL_MASK
    down_blk = ((board >> 8) | ROW_7_MASK) & FULL_MASK
    h4 = empty & left_blk & right_blk & up_blk & down_blk
    ul = up_blk & left_blk
    dr = down_blk & right_blk
    h34 = empty & ((ul & (right_blk | down_blk)) | (dr & (up_blk | left_blk)))
    h3 = h34 & ~h4
    holes = h4.bit_count() * 3 + h3.bit_count()
    trans = ((board ^ (board >> 1)) & NOT_COL_7).bit_count() + (board ^ (board >> 8)).bit_count()
    h_adj = (board & ((board >> 1) & NOT_COL_7)).bit_count()
    v_adj = (board & (board >> 8)).bit_count()
    order_pct = max(0, min(100, 50 + ((h_adj + v_adj) * 8 - holes * 22 - trans * 3) // 3))
    return holes, trans, order_pct


def _evaluate_next_round_fast(board: int, turns_without_clear: int) -> tuple[float, int]:
    occ = board.bit_count()
    e = (~board) & FULL_MASK
    h2 = e & ((e >> 1) & NOT_COL_7)
    h3 = h2 & ((e >> 2) & NOT_COL_67)
    h4 = h2 & ((h2 >> 2) & NOT_COL_67)
    fit_1x5 = (h4 & ((e >> 4) & LEFT_4_COLS)).bit_count()
    v2 = e & (e >> 8)
    v4 = v2 & (v2 >> 16)
    fit_5x1 = (v4 & (e >> 32)).bit_count()
    fit_3x3 = (h3 & (h3 >> 8) & (h3 >> 16)).bit_count()
    fit_2x2 = (h2 & (h2 >> 8)).bit_count()

    score = min(fit_3x3, 12) * 15.0 + min(fit_1x5 + fit_5x1, 18) * 7.0 + min(fit_2x2, 24) * 2.5
    if fit_3x3 == 0: score -= 440.0
    if fit_1x5 == 0 and fit_5x1 == 0: score -= 290.0
    if fit_2x2 < 4: score -= 180.0

    charge_mult = 1.45 if turns_without_clear == 0 else (1.20 if turns_without_clear == 1 else 0.90)
    ready_lines = 0
    for r in range(8):
        cnt = (board & ROW_MASKS[r]).bit_count()
        if cnt == 7: score += 80.0 * charge_mult; ready_lines += 2
        elif cnt == 6: score += 42.0 * charge_mult; ready_lines += 1
    for c in range(8):
        cnt = (board & COL_MASKS[c]).bit_count()
        if cnt == 7: score += 80.0 * charge_mult; ready_lines += 2
        elif cnt == 6: score += 42.0 * charge_mult; ready_lines += 1

    if occ == 0: score -= 240.0
    elif occ < 6: score -= (6 - occ) * 35.0
    elif 10 <= occ <= 28 and ready_lines >= 2: score += 150.0 if turns_without_clear < 2 else 110.0

    return score, min(100, int(round((ready_lines * 11.0) + min(fit_3x3, 6) * 4.0)))


def _build_coaching_lists(
    board: int, total_lines: int, max_single_clear: int, clear_steps: int,
    turns_without_clear: int, holes: int, trans: int, order_pct: int, ready_pct: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    dos: list[str] = []
    donts: list[str] = []
    t_idx = max(0, min(2, turns_without_clear))

    if max_single_clear >= 3:
        dos.append(f"Romper {max_single_clear} lineas de golpe (x{max_single_clear})")
    elif t_idx == 2:
        dos.append("Salvar racha en turno limite (2/3)" if clear_steps >= 1 else "Limpieza urgente: ultimo turno")
    elif t_idx == 0 and clear_steps == 0:
        dos.append("Acumular bloques ordenados (margen 0/3)")
    elif total_lines >= 2:
        dos.append(f"Limpiar {total_lines} lineas en el turno")
    elif clear_steps >= 1:
        dos.append("Mantener la racha con limpieza activa")
    else:
        dos.append("Cargar filas/columnas a 6-7/8")

    dos.append("Mantener bloques compactos" if order_pct >= 60 else "Agrupar bloques sin huecos sueltos")
    if ready_pct >= 45:
        dos.append("Dejar hueco libre para 3x3 / 1x5")

    donts.append(f"Dejar {holes} hueco(s) aislado(s)" if holes > 0 else "Aislar casillas vacias")
    if t_idx == 0 and max_single_clear == 1:
        donts.append("Romper 1 linea prematura si cabe 3x")
    elif t_idx == 2:
        donts.append("Cerrar mano sin limpiar (rompe racha)")
    elif trans > 36:
        donts.append("Fragmentar tablero con bordes dentados")
    else:
        donts.append("Saturar tablero sin salida a 3x3")

    return tuple(dos[:3]), tuple(donts[:3])


def _solve_cpp(
    lib: ctypes.CDLL, board: int, pieces: tuple[DetectedPiece, ...],
    t_idx: int, streak_active: bool, beam_width: int,
) -> Optional[TurnPlan]:
    t0 = time.perf_counter()
    n = min(3, len(pieces))
    rows_arr = (ctypes.c_int * 3)()
    cols_arr = (ctypes.c_int * 3)()
    masks_arr = (ctypes.c_uint64 * 3)()
    rel_by_idx: list[list[tuple[int, int]]] = []

    for i in range(n):
        p = pieces[i]
        rows_arr[i] = p.rows
        cols_arr[i] = p.cols
        b_mask, rel = _base_mask_and_cells(p.matrix)
        masks_arr[i] = b_mask
        rel_by_idx.append(rel)

    out_moves = (ctypes.c_int * 18)()
    out_stats = (ctypes.c_int * 6)()
    out_score = ctypes.c_double()

    ok = lib.solve_turn_cpp(
        ctypes.c_uint64(board), ctypes.c_int(n),
        rows_arr, cols_arr, masks_arr,
        ctypes.c_int(t_idx), ctypes.c_int(1 if streak_active else 0),
        ctypes.c_int(max(beam_width, 120)),
        out_moves, out_stats, ctypes.byref(out_score),
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if ok == 0 or out_stats[0] <= 0:
        return None

    seq_len, total_lines, est_pts = int(out_stats[0]), int(out_stats[1]), int(out_stats[2])
    ready_pct, order_pct, max_single = int(out_stats[3]), int(out_stats[4]), int(out_stats[5])

    moves: list[PlannedMove] = []
    clear_steps = 0
    for s in range(seq_len):
        p_idx = int(out_moves[s * 6 + 0])
        ar, ac, cleared = int(out_moves[s * 6 + 1]), int(out_moves[s * 6 + 2]), int(out_moves[s * 6 + 3])
        b_after = (int(out_moves[s * 6 + 4]) & 0xFFFFFFFF) | ((int(out_moves[s * 6 + 5]) & 0xFFFFFFFF) << 32)
        if cleared > 0:
            clear_steps += 1
        p_mask = 0
        abs_cells: list[tuple[int, int]] = []
        for dr, dc in rel_by_idx[p_idx]:
            rr, cc = ar + dr, ac + dc
            p_mask |= 1 << (rr * 8 + cc)
            abs_cells.append((rr, cc))
        moves.append(PlannedMove(s + 1, pieces[p_idx], ar, ac, p_mask, tuple(abs_cells), cleared, b_after))

    final_board = moves[-1].board_after
    holes, trans, _ = _order_and_holes_fast(final_board)
    dos, donts = _build_coaching_lists(final_board, total_lines, max_single, clear_steps, t_idx, holes, trans, order_pct, ready_pct)
    return TurnPlan(
        source_board=board, moves=tuple(moves), total_lines_cleared=total_lines,
        estimated_points=est_pts, heuristic_score=float(out_score.value), solve_time_ms=dt_ms,
        keeps_streak=(total_lines > 0 or t_idx < 2), next_round_ready_pct=ready_pct,
        order_score_pct=order_pct, combo_turn_idx=t_idx,
        strategy_mode=f"C++ {_mode_label(t_idx)}", dos_list=dos, donts_list=donts,
    )


def solve_best_turn(
    board: int, pieces: tuple[DetectedPiece, ...],
    turns_without_clear: int = 0, streak_active: bool = True, beam_width: int = 85,
) -> Optional[TurnPlan]:
    if not pieces:
        return None
    t_idx = max(0, min(2, turns_without_clear))

    cpp_lib = _load_cpp_solver()
    if cpp_lib is not None:
        res = _solve_cpp(cpp_lib, board, pieces, t_idx, streak_active, beam_width)
        if res is not None:
            return res

    t0 = time.perf_counter()
    placements_by_slot = {p.slot_index: _build_placements(p.matrix) for p in pieces}
    active_pieces = [p for p in pieces if len(placements_by_slot.get(p.slot_index, ())) > 0]
    if not active_pieces:
        return None

    best_score, best_seq, best_max_len = float("-inf"), None, 0
    best_lines = best_clears = best_max_single = best_all_clears = best_ready_pct = best_order_pct = 0
    best_board = board
    n = len(active_pieces)

    for perm in permutations(range(n)):
        beam = [(0.0, board, 0, 0, 0, 0.0, 0.0, 0, 0, 0, [])]
        for step_idx, p_idx in enumerate(perm):
            is_last = step_idx == n - 1
            step_w = float(n - step_idx)
            piece = active_pieces[p_idx]
            seen = {}
            for _, cur_b, acc_l, acc_c, acc_max_s, acc_burst, acc_ac_b, acc_ac_cnt, _, _, seq in beam:
                for ar, ac, p_mask, cells in placements_by_slot[piece.slot_index]:
                    if (cur_b & p_mask) != 0:
                        continue
                    nxt_b, cleared = apply_move_bitboard(cur_b, p_mask)
                    nxt_l, nxt_c = acc_l + cleared, acc_c + (1 if cleared > 0 else 0)
                    nxt_max_s = max(acc_max_s, cleared)
                    burst = acc_burst + (float(_single_move_clear_points(cleared)) * 1.55 + 12.0 * step_w if cleared > 0 else 0.0)
                    hit_ac = nxt_b == 0
                    nxt_ac_cnt = acc_ac_cnt + (1 if hit_ac else 0)
                    nxt_ac_b = acc_ac_b + (1200.0 + 250.0 * step_w if hit_ac else 0.0)
                    occ = nxt_b.bit_count()
                    holes, trans, order_pct = _order_and_holes_fast(nxt_b)
                    sc = nxt_l * 320.0 + burst + nxt_ac_b - occ * 17.0 - holes * 40.0 - trans * 3.6 + (order_pct - 50) * 2.5
                    ready_pct = 0
                    if is_last:
                        sc += (1850.0 if (t_idx == 2 and nxt_c > 0) else (-2200.0 if t_idx == 2 else 0.0))
                        n_sc, ready_pct = _evaluate_next_round_fast(nxt_b, t_idx)
                        sc += n_sc
                    sc += (step_idx + 1) * 500.0
                    key = (nxt_b, nxt_l, nxt_c, nxt_max_s)
                    if key not in seen or sc > seen[key][0]:
                        mv = PlannedMove(step_idx + 1, piece, ar, ac, p_mask, cells, cleared, nxt_b)
                        seen[key] = (sc, nxt_b, nxt_l, nxt_c, nxt_max_s, burst, nxt_ac_b, nxt_ac_cnt, ready_pct, order_pct, seq + [mv])
            nxt_beam = list(seen.values())
            if not nxt_beam:
                break
            nxt_beam.sort(key=lambda x: x[0], reverse=True)
            beam = nxt_beam[:beam_width] if not is_last else nxt_beam

        for f_sc, f_b, f_l, f_c, f_ms, _, _, f_ac, f_rp, f_op, f_seq in beam:
            if len(f_seq) > best_max_len or (len(f_seq) == best_max_len and f_sc > best_score):
                best_max_len, best_score, best_seq = len(f_seq), f_sc, f_seq
                best_lines, best_clears, best_max_single = f_l, f_c, f_ms
                best_all_clears, best_ready_pct, best_order_pct, best_board = f_ac, f_rp, f_op, f_b

    dt_ms = (time.perf_counter() - t0) * 1000.0
    if not best_seq:
        return None
    holes, trans, _ = _order_and_holes_fast(best_board)
    dos, donts = _build_coaching_lists(best_board, best_lines, best_max_single, best_clears, t_idx, holes, trans, best_order_pct, best_ready_pct)
    pts = sum(m.piece.block_count for m in best_seq) * 10 + sum(_single_move_clear_points(m.lines_cleared) for m in best_seq) + best_all_clears * 300
    return TurnPlan(board, tuple(best_seq), best_lines, pts, best_score, dt_ms, (best_lines > 0 or t_idx < 2), best_ready_pct, best_order_pct, t_idx, _mode_label(t_idx), dos, donts)
