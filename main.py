from __future__ import annotations

import argparse
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np

from src.solver import PlannedMove, TurnPlan, solve_best_turn
from src.usb_capture import IPhoneUSBCapture, run_usb_diagnostics
from src.vision import (
    DEFAULT_CONFIG_PATH,
    CalibrationConfig,
    GameObservation,
    TemporalStabilityFilter,
    analyze_frame,
    draw_calibration_overlay,
    load_calibration,
    norm_to_pixels,
    run_interactive_calibration,
)

MOVE_COLORS = (
    (118, 230, 0),   # 1: Verde
    (255, 196, 0),   # 2: Cian
    (220, 82, 255),  # 3: Magenta
)


class ComboTracker:
    def __init__(self) -> None:
        self.turns_without_clear: int = 0
        self.combo_streak: int = 0
        self._hand_start_occ: Optional[int] = None
        self._hand_total_blocks: int = 0
        self._cleared_this_hand: bool = False
        self._prev_occ: Optional[int] = None
        self._prev_rem_blocks: int = 0
        self._prev_ocr: Optional[int] = None
        self._last_3piece_sig: Optional[tuple] = None

    def reset(self) -> None:
        self.turns_without_clear = 0
        self.combo_streak = 0
        self._hand_start_occ = None
        self._hand_total_blocks = 0
        self._cleared_this_hand = False
        self._prev_occ = None
        self._prev_rem_blocks = 0
        self._prev_ocr = None
        self._last_3piece_sig = None

    def cycle_turn_manual(self) -> None:
        self.turns_without_clear = (self.turns_without_clear + 1) % 3
        self._cleared_this_hand = False

    def update(self, obs: GameObservation) -> bool:
        prev_turn = self.turns_without_clear
        cur_occ = obs.board_bitboard.bit_count()
        cur_blocks = sum(p.block_count for p in obs.pieces)
        n_pieces = len(obs.pieces)

        if obs.ocr_score is not None:
            if self._prev_ocr is not None and obs.ocr_score + 200 < self._prev_ocr:
                self.reset()
            self._prev_ocr = obs.ocr_score

        if n_pieces == 3:
            hand_sig = (obs.board_bitboard, tuple((p.slot_index, p.matrix) for p in obs.pieces))
            if hand_sig != self._last_3piece_sig:
                self._last_3piece_sig = hand_sig
                if self._hand_start_occ is not None:
                    cleared_prev = self._cleared_this_hand or (
                        (self._hand_start_occ + self._hand_total_blocks - cur_occ) >= 8
                    )
                    if cleared_prev:
                        self.turns_without_clear = 0
                        if not self._cleared_this_hand:
                            self.combo_streak += 1
                    elif cur_occ >= self._hand_start_occ:
                        if self.turns_without_clear >= 2:
                            self.combo_streak = 0
                        self.turns_without_clear = min(2, self.turns_without_clear + 1)
                    else:
                        self.turns_without_clear = 0
                        self.combo_streak = 0

                self._hand_start_occ = cur_occ
                self._hand_total_blocks = cur_blocks
                self._cleared_this_hand = False
                self._prev_occ = cur_occ
                self._prev_rem_blocks = cur_blocks
        elif 0 < n_pieces < 3:
            if self._hand_start_occ is not None and self._prev_occ is not None:
                placed_now = max(0, self._prev_rem_blocks - cur_blocks)
                if placed_now > 0 and (self._prev_occ + placed_now - cur_occ) >= 8:
                    if not self._cleared_this_hand:
                        self._cleared_this_hand = True
                        self.turns_without_clear = 0
                        self.combo_streak += 1
                self._prev_occ = cur_occ
                self._prev_rem_blocks = cur_blocks

        return self.turns_without_clear != prev_turn


class PlanExecutionTracker:
    def __init__(self) -> None:
        self.plan: Optional[TurnPlan] = None
        self.step_idx: int = 0

    def reset(self) -> None:
        self.plan = None
        self.step_idx = 0

    def set_plan(self, plan: Optional[TurnPlan]) -> None:
        self.plan = plan
        self.step_idx = 0

    def current_move(self) -> Optional[PlannedMove]:
        if self.plan is None or self.step_idx < 0 or self.step_idx >= len(self.plan.moves):
            return None
        return self.plan.moves[self.step_idx]

    def expected_board(self) -> Optional[int]:
        if self.plan is None or self.step_idx >= len(self.plan.moves):
            return None
        if self.step_idx == 0:
            return self.plan.source_board
        return self.plan.moves[self.step_idx - 1].board_after

    def sync_with_observation(self, raw_obs: GameObservation, stable_changed: bool) -> bool:
        if self.plan is None or not self.plan.moves:
            return False

        cur_board = raw_obs.board_bitboard
        live_by_slot = {p.slot_index: p for p in raw_obs.pieces}

        while self.step_idx < len(self.plan.moves):
            mv = self.plan.moves[self.step_idx]
            if cur_board == mv.board_after and mv.piece.slot_index not in live_by_slot:
                self.step_idx += 1
            else:
                break

        if self.step_idx >= len(self.plan.moves):
            self.reset()
            return False

        cur_mv = self.plan.moves[self.step_idx]
        live_piece = live_by_slot.get(cur_mv.piece.slot_index)
        if live_piece is not None and live_piece.matrix != cur_mv.piece.matrix:
            if stable_changed:
                self.reset()
                return True
            return False

        exp_board = self.expected_board()
        if cur_board == exp_board:
            return False

        if stable_changed:
            self.reset()
            return True

        return False
class AsyncSolverWorker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending_obs: Optional[GameObservation] = None
        self._pending_turns_no_clear: int = 0
        self._pending_streak_active: bool = True
        self._pending_seq: int = 0
        self._solved_seq: int = 0
        self._latest_plan: Optional[TurnPlan] = None
        self._plan_version: int = 0
        self._solving: bool = False
        self._event = threading.Event()
        self._running = True
        self._thread = threading.Thread(target=self._run, name="SolverWorkerThread", daemon=True)
        self._thread.start()

    def submit(
        self,
        obs: Optional[GameObservation],
        turns_without_clear: int = 0,
        streak_active: bool = True,
    ) -> None:
        with self._lock:
            self._pending_seq += 1
            self._pending_obs = obs
            self._pending_turns_no_clear = turns_without_clear
            self._pending_streak_active = streak_active
            self._latest_plan = None
            if obs is None or not obs.pieces:
                self._solved_seq = self._pending_seq
                return
        self._event.set()

    def get_plan(self) -> tuple[Optional[TurnPlan], int, bool]:
        with self._lock:
            return self._latest_plan, self._plan_version, self._solving

    def stop(self) -> None:
        self._running = False
        self._event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _run(self) -> None:
        while self._running:
            self._event.wait(timeout=0.2)
            self._event.clear()
            while self._running:
                with self._lock:
                    if self._solved_seq == self._pending_seq:
                        break
                    target_seq = self._pending_seq
                    target_obs = self._pending_obs
                    target_turns = self._pending_turns_no_clear
                    target_streak = self._pending_streak_active
                    if target_obs is None or not target_obs.pieces:
                        self._latest_plan = None
                        self._solved_seq = target_seq
                        continue
                    self._solving = True

                plan = solve_best_turn(
                    target_obs.board_bitboard,
                    target_obs.pieces,
                    turns_without_clear=target_turns,
                    streak_active=target_streak,
                )
                with self._lock:
                    if target_seq == self._pending_seq:
                        self._latest_plan = plan
                        self._plan_version += 1
                    self._solved_seq = target_seq
                    self._solving = False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Block Blast Assistant (USB iPhone 16)")
    p.add_argument("--diagnose", action="store_true", help="Diagnostico de conexion USB")
    p.add_argument("--calibrate", action="store_true", help="Calibracion visual con raton")
    p.add_argument("--window", type=str, default=None, help="Capturar ventana espejo a 60 FPS (ej. UxPlay/AirPlay)")
    p.add_argument("--height", type=int, default=740, help="Altura de ventana en monitor")
    p.add_argument("--debug-grid", action="store_true", help="Mostrar rejilla de calibracion")
    return p.parse_args()


def wait_first_frame(capture: IPhoneUSBCapture, timeout: float = 15.0) -> Optional[np.ndarray]:
    end = time.time() + timeout
    last = ""
    while time.time() < end:
        frame, _ = capture.get_frame()
        if frame is not None:
            return frame
        st = capture.get_status()
        msg = f"[{st.state}] {st.detail}"
        if msg != last:
            print(msg)
            last = msg
        time.sleep(0.05)
    return None


def waiting_canvas(state: str, detail: str) -> np.ndarray:
    img = np.full((740, 400, 3), (24, 24, 28), dtype=np.uint8)
    cv2.putText(img, "Block Blast Assistant (USB)", (24, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 230, 118), 2, cv2.LINE_AA)
    cv2.putText(img, f"Estado: {state}", (24, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 200, 255), 2, cv2.LINE_AA)
    words, lines, cur = detail.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 <= 38:
            cur = f"{cur} {w}".strip()
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    for i, line in enumerate(lines[:8]):
        cv2.putText(img, line, (24, 160 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (225, 225, 225), 1, cv2.LINE_AA)
    cv2.putText(img, "Pulsa [Q] para salir", (24, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 160, 170), 1, cv2.LINE_AA)
    return img


def draw_badge(img: np.ndarray, center: tuple[int, int], text: str, color: tuple[int, int, int], r: int = 16) -> None:
    cx, cy = center
    cv2.circle(img, (cx, cy), r + 2, (15, 15, 20), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.putText(img, text, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (15, 15, 20), 2, cv2.LINE_AA)


def render_overlay(
    frame: np.ndarray,
    cfg: CalibrationConfig,
    obs: Optional[GameObservation],
    tracker: PlanExecutionTracker,
    show_all_steps: bool,
    debug_grid: bool,
) -> np.ndarray:
    vis = draw_calibration_overlay(frame, cfg) if debug_grid else frame.copy()
    h, w = vis.shape[:2]
    bx1, by1, bx2, by2 = norm_to_pixels(cfg.board_rect, w, h)
    cw, ch = max(bx2 - bx1, 8) / 8.0, max(by2 - by1, 8) / 8.0

    cv2.rectangle(vis, (bx1, by1), (bx2, by2), (70, 210, 130), 2)
    tx1, ty1, tx2, ty2 = norm_to_pixels(cfg.tray_rect, w, h)
    cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), (210, 155, 40), 2)
    if cfg.score_rect is not None:
        sx1, sy1, sx2, sy2 = norm_to_pixels(cfg.score_rect, w, h)
        cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (0, 220, 255), 2)

    plan = tracker.plan
    cur_mv = tracker.current_move()
    exp_board = tracker.expected_board()
    if plan is None or cur_mv is None or obs is None or exp_board is None:
        return vis

    if obs.board_bitboard != exp_board:
        return vis
    if (obs.board_bitboard & cur_mv.placement_mask) != 0:
        return vis

    live_by_slot = {p.slot_index: p for p in obs.pieces}
    live_cur = live_by_slot.get(cur_mv.piece.slot_index)
    if live_cur is None or live_cur.matrix != cur_mv.piece.matrix:
        return vis

    moves_to_draw = plan.moves[tracker.step_idx :] if show_all_steps else (cur_mv,)

    board_crop = vis[by1:by2, bx1:bx2].copy()
    visits: dict[tuple[int, int], int] = {}

    for mv in moves_to_draw:
        color = MOVE_COLORS[min(len(MOVE_COLORS) - 1, mv.step_order - 1)]
        label = str(mv.step_order)

        live_piece = live_by_slot.get(mv.piece.slot_index, mv.piece)
        px1, py1, px2, py2 = live_piece.bbox_px
        cv2.rectangle(vis, (max(0, px1 - 5), max(0, py1 - 5)), (min(w - 1, px2 + 5), min(h - 1, py2 + 5)), color, 3, cv2.LINE_AA)
        draw_badge(vis, ((px1 + px2) // 2, max(18, py1 - 12)), label, color, r=16)

        cell_set = set(mv.cells)
        for rr, cc in mv.cells:
            lcx1, lcy1 = int(round(cc * cw)) + 2, int(round(rr * ch)) + 2
            lcx2, lcy2 = int(round((cc + 1) * cw)) - 2, int(round((rr + 1) * ch)) - 2
            cv2.rectangle(board_crop, (lcx1, lcy1), (lcx2, lcy2), color, -1)

            gcx1, gcy1 = bx1 + lcx1, by1 + lcy1
            gcx2, gcy2 = bx1 + lcx2, by1 + lcy2
            if (rr - 1, cc) not in cell_set:
                cv2.line(vis, (gcx1, gcy1), (gcx2, gcy1), color, 3, cv2.LINE_AA)
            if (rr + 1, cc) not in cell_set:
                cv2.line(vis, (gcx1, gcy2), (gcx2, gcy2), color, 3, cv2.LINE_AA)
            if (rr, cc - 1) not in cell_set:
                cv2.line(vis, (gcx1, gcy1), (gcx1, gcy2), color, 3, cv2.LINE_AA)
            if (rr, cc + 1) not in cell_set:
                cv2.line(vis, (gcx2, gcy1), (gcx2, gcy2), color, 3, cv2.LINE_AA)

    cv2.addWeighted(board_crop, 0.36, vis[by1:by2, bx1:bx2], 0.64, 0.0, dst=vis[by1:by2, bx1:bx2])

    for mv in moves_to_draw:
        color = MOVE_COLORS[min(len(MOVE_COLORS) - 1, mv.step_order - 1)]
        avg_r = sum(r for r, _ in mv.cells) / len(mv.cells)
        avg_c = sum(c for _, c in mv.cells) / len(mv.cells)
        anchor = min(mv.cells, key=lambda rc: (rc[0] - avg_r) ** 2 + (rc[1] - avg_c) ** 2)
        v = visits.get(anchor, 0)
        visits[anchor] = v + 1
        cx = bx1 + int(round((anchor[1] + 0.5) * cw)) + v * 12
        cy = by1 + int(round((anchor[0] + 0.5) * ch)) + v * 12
        draw_badge(vis, (cx, cy), str(mv.step_order), color, r=15)

    return vis


def _append_coaching_panel(
    disp: np.ndarray,
    tracker: PlanExecutionTracker,
    combo: ComboTracker,
    ocr_score: Optional[int],
    delta_pts: Optional[int],
    show_all_steps: bool,
) -> np.ndarray:
    dw = disp.shape[1]
    panel_h = 124
    panel = np.full((panel_h, dw, 3), (18, 18, 22), dtype=np.uint8)
    cv2.line(panel, (0, 0), (dw, 0), (55, 55, 65), 1)

    plan = tracker.plan
    cur_mv = tracker.current_move()
    if plan is None or cur_mv is None:
        cv2.putText(panel, f"Sincronizando... | Ventana Combo: {combo.turns_without_clear}/3", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 215, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, "+ Acumular bloques ordenados y cargar lineas", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 235, 140), 1, cv2.LINE_AA)
        cv2.putText(panel, "- Evitar huecos aislados y romper la racha", (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 130, 255), 1, cv2.LINE_AA)
        return np.vstack([disp, panel])

    pts_str = f"Pts: {ocr_score}" if ocr_score is not None else f"Est: +{plan.estimated_points}"
    if delta_pts is not None:
        sign = "+" if delta_pts >= 0 else ""
        pts_str = f"{pts_str} ({sign}{delta_pts})"

    step_str = f"Paso {tracker.step_idx + 1}/{len(plan.moves)}"
    header = f"{step_str} | {pts_str} | Orden: {plan.order_score_pct}% | Racha: {combo.combo_streak}x"
    cv2.putText(panel, header[:54], (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 230, 118), 1, cv2.LINE_AA)

    y = 38
    for item in plan.dos_list[:2]:
        cv2.putText(panel, f"+ {item}"[:48], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 235, 140), 1, cv2.LINE_AA)
        y += 18

    for item in plan.donts_list[:2]:
        cv2.putText(panel, f"- {item}"[:48], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 130, 255), 1, cv2.LINE_AA)
        y += 18

    vista_lbl = "TODOS" if show_all_steps else "1 A 1"
    cv2.putText(panel, f"[V] Vista:{vista_lbl} | [T] Turno combo | [R] Recalc", (10, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (165, 165, 175), 1, cv2.LINE_AA)
    return np.vstack([disp, panel])


def main() -> int:
    args = parse_args()
    if args.diagnose:
        ok, lines = run_usb_diagnostics()
        for line in lines:
            print(line)
        return 0 if ok else 1

    capture = IPhoneUSBCapture(downsample=2, window_title=args.window, target_fps=60)
    capture.start()
    solver_worker = AsyncSolverWorker()

    try:
        if args.calibrate:
            if wait_first_frame(capture, 20.0) is None:
                print("[ERROR] Sin imagen del iPhone.")
                return 1
            if run_interactive_calibration(lambda: capture.get_frame()[0], DEFAULT_CONFIG_PATH, args.height) is None:
                return 1

        cfg = load_calibration(DEFAULT_CONFIG_PATH)
        win = "Block Blast Assistant - Guia en Tiempo Real"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

        filt = TemporalStabilityFilter(required_consecutive=2)
        combo = ComboTracker()
        tracker = PlanExecutionTracker()
        last_id = -1
        last_plan_version = -1
        obs: Optional[GameObservation] = None
        cached_disp: Optional[np.ndarray] = None
        prev_ocr_score: Optional[int] = None
        last_delta_pts: Optional[int] = None
        show_all_steps = False
        force = False

        while True:
            st = capture.get_status()
            frame, fid = capture.get_frame_if_newer(last_id)

            if frame is None and cached_disp is None:
                cached_disp = waiting_canvas(st.state, st.detail)
            elif frame is not None:
                last_id = fid
                raw_obs: Optional[GameObservation] = None

                worker_plan, plan_ver, solving = solver_worker.get_plan()
                if plan_ver != last_plan_version:
                    last_plan_version = plan_ver
                    tracker.set_plan(worker_plan)

                if cfg is not None:
                    raw_obs = analyze_frame(frame, cfg)
                    obs, changed = filt.update(raw_obs, force=force)
                    force = False

                    if obs is not None and obs.ocr_score is not None:
                        if prev_ocr_score is not None and obs.ocr_score != prev_ocr_score:
                            last_delta_pts = obs.ocr_score - prev_ocr_score
                        prev_ocr_score = obs.ocr_score

                    if obs is not None:
                        combo.update(obs)

                    plan_invalidated = tracker.sync_with_observation(raw_obs, changed)
                    need_solve = False
                    if obs is not None and obs.pieces:
                        if plan_invalidated:
                            need_solve = True
                        elif tracker.plan is None and changed and not solving:
                            need_solve = True

                    if need_solve and obs is not None:
                        solver_worker.submit(
                            obs,
                            turns_without_clear=combo.turns_without_clear,
                            streak_active=(combo.combo_streak > 0 or combo.turns_without_clear > 0),
                        )

                active_obs = raw_obs if raw_obs is not None else obs
                vis = render_overlay(frame, cfg, active_obs, tracker, show_all_steps, args.debug_grid) if cfg is not None else frame
                h, w = vis.shape[:2]
                sc = min(1.0, args.height / float(h))
                disp = cv2.resize(vis, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_LINEAR)

                _, dw = disp.shape[:2]
                cv2.rectangle(disp, (0, 0), (dw, 76), (18, 18, 22), -1)
                l1 = f"{st.device_name or 'iPhone 16'} | {st.fps:.1f} FPS ({st.latency_ms:.0f} ms)"

                cur_mv = tracker.current_move()
                exp_b = tracker.expected_board()
                live_ok = False
                if active_obs is not None and cur_mv is not None:
                    lp = next((p for p in active_obs.pieces if p.slot_index == cur_mv.piece.slot_index), None)
                    live_ok = (lp is not None and lp.matrix == cur_mv.piece.matrix)

                if cfg is None:
                    l2, l3 = "Sin calibrar -> Pulsa [C]", "[C] Calibrar | [Q] Salir"
                elif tracker.plan is not None and cur_mv is not None and active_obs is not None and active_obs.board_bitboard == exp_b and live_ok:
                    p = tracker.plan
                    l2 = f"+{p.estimated_points} pts | {p.strategy_mode} | {p.total_lines_cleared}L | Sig:{p.next_round_ready_pct}%"
                    l3 = f"Solver:{p.solve_time_ms:.0f}ms | [V]Vista | [T]Turno | [C]Calib | [Q]Salir"
                else:
                    n_p = len(active_obs.pieces) if active_obs else 0
                    l2 = f"Estabilizando tablero (piezas: {n_p}) | Combo {combo.turns_without_clear}/3"
                    l3 = "[V] Vista | [T] Turno | [C] Calibrar | [R] Recalc | [Q] Salir"

                cv2.putText(disp, l1, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (0, 230, 118), 1, cv2.LINE_AA)
                cv2.putText(disp, l2, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 215, 255), 1, cv2.LINE_AA)
                cv2.putText(disp, l3, (10, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (210, 210, 215), 1, cv2.LINE_AA)

                ocr_val = obs.ocr_score if obs is not None else None
                valid_tracker = tracker if (tracker.plan is not None and active_obs is not None and active_obs.board_bitboard == exp_b and live_ok) else PlanExecutionTracker()
                disp = _append_coaching_panel(disp, valid_tracker, combo, ocr_val, last_delta_pts, show_all_steps)
                cached_disp = disp
            else:
                time.sleep(0.003)

            if cached_disp is not None:
                cv2.imshow(win, cached_disp)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            elif key in (ord("v"), ord("V")):
                show_all_steps = not show_all_steps
                last_id = -1
            elif key in (ord("t"), ord("T")):
                combo.cycle_turn_manual()
                filt.reset()
                tracker.reset()
                solver_worker.submit(None)
                force = True
                last_id = -1
            elif key in (ord("r"), ord("R")):
                filt.reset()
                combo.reset()
                tracker.reset()
                solver_worker.submit(None)
                force = True
                last_id = -1
            elif key in (ord("c"), ord("C")):
                cv2.destroyWindow(win)
                nc = run_interactive_calibration(lambda: capture.get_frame()[0], DEFAULT_CONFIG_PATH, args.height)
                if nc is not None:
                    cfg = nc
                    filt.reset()
                    combo.reset()
                    tracker.reset()
                    solver_worker.submit(None)
                    force = True
                    last_id = -1
                cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    finally:
        solver_worker.stop()
        capture.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
