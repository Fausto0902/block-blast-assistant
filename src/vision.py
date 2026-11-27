from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

DEFAULT_CONFIG_PATH = Path("config.json")


@dataclass
class CalibrationConfig:
    board_rect: tuple[float, float, float, float]
    tray_rect: tuple[float, float, float, float]
    score_rect: Optional[tuple[float, float, float, float]] = None
    ref_width: int = 0
    ref_height: int = 0

    def to_dict(self) -> dict:
        out = {
            "board_rect": [round(v, 6) for v in self.board_rect],
            "tray_rect": [round(v, 6) for v in self.tray_rect],
            "ref_width": self.ref_width,
            "ref_height": self.ref_height,
        }
        if self.score_rect is not None:
            out["score_rect"] = [round(v, 6) for v in self.score_rect]
        return out

    @classmethod
    def from_dict(cls, data: dict) -> CalibrationConfig:
        b = tuple(float(v) for v in data["board_rect"])
        t = tuple(float(v) for v in data["tray_rect"])
        if len(b) != 4 or len(t) != 4:
            raise ValueError("Coordenadas invalidas en config.json")
        sr_raw = data.get("score_rect")
        sr: Optional[tuple[float, float, float, float]] = None
        if isinstance(sr_raw, (list, tuple)) and len(sr_raw) == 4:
            sr = (float(sr_raw[0]), float(sr_raw[1]), float(sr_raw[2]), float(sr_raw[3]))
        return cls(
            board_rect=(b[0], b[1], b[2], b[3]),
            tray_rect=(t[0], t[1], t[2], t[3]),
            score_rect=sr,
            ref_width=int(data.get("ref_width", 0)),
            ref_height=int(data.get("ref_height", 0)),
        )


@dataclass(frozen=True)
class DetectedPiece:
    slot_index: int
    matrix: tuple[tuple[int, ...], ...]
    bbox_px: tuple[int, int, int, int]

    @property
    def rows(self) -> int:
        return len(self.matrix)

    @property
    def cols(self) -> int:
        return len(self.matrix[0]) if self.matrix else 0

    @property
    def block_count(self) -> int:
        return sum(sum(r) for r in self.matrix)


@dataclass(frozen=True)
class GameObservation:
    board_bitboard: int
    board_grid: tuple[tuple[int, ...], ...]
    pieces: tuple[DetectedPiece, ...]
    ocr_score: Optional[int] = None
    is_unstable: bool = False

    @property
    def signature(self) -> tuple:
        return (self.board_bitboard, tuple((p.slot_index, p.matrix) for p in self.pieces))


class TemporalStabilityFilter:
    def __init__(self, required_consecutive: int = 2) -> None:
        self.required_consecutive = max(1, required_consecutive)
        self._last_sig: Optional[tuple] = None
        self._streak: int = 0
        self._confirmed: Optional[GameObservation] = None

    def reset(self) -> None:
        self._last_sig = None
        self._streak = 0
        self._confirmed = None

    def update(self, obs: GameObservation, force: bool = False) -> tuple[Optional[GameObservation], bool]:
        if obs.is_unstable and not force:
            self._streak = 0
            return self._confirmed, False
        sig = obs.signature
        if force:
            self._last_sig, self._streak, self._confirmed = sig, self.required_consecutive, obs
            return self._confirmed, True
        if sig == self._last_sig:
            self._streak += 1
        else:
            self._last_sig, self._streak = sig, 1
        if self._streak >= self.required_consecutive:
            changed = self._confirmed is None or self._confirmed.signature != sig
            self._confirmed = obs
            return self._confirmed, changed
        return self._confirmed, False


def load_calibration(path: Path = DEFAULT_CONFIG_PATH) -> Optional[CalibrationConfig]:
    if not path.exists():
        return None
    try:
        return CalibrationConfig.from_dict(json.loads(path.read_text()))
    except Exception:
        return None


def save_calibration(cfg: CalibrationConfig, path: Path = DEFAULT_CONFIG_PATH) -> None:
    path.write_text(json.dumps(cfg.to_dict(), indent=2))


def norm_to_pixels(rect: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1 = int(round(rect[0] * width)), int(round(rect[1] * height))
    x2, y2 = int(round(rect[2] * width)), int(round(rect[3] * height))
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def extract_score_value(frame: np.ndarray, cfg: CalibrationConfig) -> Optional[int]:
    if cfg.score_rect is None:
        return None
    h, w = frame.shape[:2]
    sx1, sy1, sx2, sy2 = norm_to_pixels(cfg.score_rect, w, h)
    sx1, sy1 = max(0, sx1), max(0, sy1)
    sx2, sy2 = min(w, max(sx1 + 6, sx2)), min(h, max(sy1 + 6, sy2))
    roi = frame[sy1:sy2, sx1:sx2]
    if roi.size == 0:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    bg_l = float(np.median(gray))
    diff = np.abs(gray.astype(np.float32) - bg_l)
    thresh = max(24.0, float(np.percentile(diff, 75)) * 0.75)
    mask = (diff >= thresh).astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    mask = cv2.dilate(mask, k, iterations=1)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes: list[tuple[int, int, int, int]] = []
    rh = mask.shape[0]
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if bh >= rh * 0.30 and bw >= 2 and area >= 8:
            boxes.append((int(x), int(y), int(bw), int(bh)))

    if not boxes:
        return None
    boxes.sort(key=lambda item: item[0])

    templates: dict[str, np.ndarray] = {}
    for d in "0123456789":
        t_img = np.zeros((24, 16), dtype=np.uint8)
        cv2.putText(t_img, d, (2, 20), cv2.FONT_HERSHEY_DUPLEX, 0.72, 255, 2, cv2.LINE_AA)
        templates[d] = t_img

    digits_out: list[str] = []
    for x, y, bw, bh in boxes[:10]:
        sub = mask[y : y + bh, x : x + bw]
        if sub.size == 0:
            continue
        side = max(bw, bh) + 4
        sq = np.zeros((side, side), dtype=np.uint8)
        ox = (side - bw) // 2
        oy = (side - bh) // 2
        sq[oy : oy + bh, ox : ox + bw] = sub
        cand = cv2.resize(sq, (16, 24), interpolation=cv2.INTER_AREA)

        best_d = ""
        best_corr = -1.0
        for d, tmpl in templates.items():
            res = float(np.mean((cand.astype(np.float32) / 255.0) * (tmpl.astype(np.float32) / 255.0)))
            if res > best_corr:
                best_corr = res
                best_d = d
        if best_d and best_corr >= 0.14:
            digits_out.append(best_d)

    if not digits_out:
        return None
    try:
        return int("".join(digits_out))
    except ValueError:
        return None


def _estimate_empty_cell_lab(c_lab: np.ndarray, c_inner_std: np.ndarray) -> np.ndarray:
    flat_lab = c_lab.reshape(64, 3)
    flat_std = c_inner_std.reshape(64)
    flat_l = flat_lab[:, 0]

    empty_score = -flat_l - 2.2 * flat_std
    top_empty_idx = np.argsort(-empty_score)[:10]
    cand_lab = flat_lab[top_empty_idx]
    if len(cand_lab) == 1:
        return cand_lab[0]
    dists = np.linalg.norm(cand_lab[:, None, :] - cand_lab[None, :, :], axis=2)
    k_nn = min(4, len(cand_lab) - 1)
    nn_sums = np.partition(dists, k_nn, axis=1)[:, :k_nn].sum(axis=1)
    return cand_lab[int(np.argmin(nn_sums))]


def extract_board_state(frame: np.ndarray, cfg: CalibrationConfig) -> tuple[int, tuple[tuple[int, ...], ...], bool]:
    h, w = frame.shape[:2]
    bx1, by1, bx2, by2 = norm_to_pixels(cfg.board_rect, w, h)
    bx1, by1 = max(0, bx1), max(0, by1)
    bx2, by2 = min(w, max(bx1 + 8, bx2)), min(h, max(by1 + 8, by2))

    board_roi = frame[by1:by2, bx1:bx2]
    hsv = cv2.cvtColor(board_roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(board_roi, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(board_roi, cv2.COLOR_BGR2GRAY)

    bh, bw = board_roi.shape[:2]
    cw, ch = bw / 8.0, bh / 8.0
    px, py = max(2, int(round(cw * 0.16))), max(2, int(round(ch * 0.16)))

    c_hsv = np.zeros((8, 8, 3), dtype=np.float32)
    c_lab = np.zeros((8, 8, 3), dtype=np.float32)
    c_std = np.zeros((8, 8), dtype=np.float32)
    c_inner_std = np.zeros((8, 8), dtype=np.float32)

    for r in range(8):
        cy = int(round((r + 0.5) * ch))
        ya, yb = max(0, cy - py), min(bh, cy + py + 1)
        gy1, gy2 = max(0, int(round((r + 0.14) * ch))), min(bh, int(round((r + 0.86) * ch)))
        for c in range(8):
            cx = int(round((c + 0.5) * cw))
            xa, xb = max(0, cx - px), min(bw, cx + px + 1)
            gx1, gx2 = max(0, int(round((c + 0.14) * cw))), min(bw, int(round((c + 0.86) * cw)))
            p_h = hsv[ya:yb, xa:xb].reshape(-1, 3)
            p_l = lab[ya:yb, xa:xb].reshape(-1, 3)
            c_hsv[r, c] = np.median(p_h, axis=0)
            c_lab[r, c] = np.median(p_l, axis=0)
            c_std[r, c] = float(np.mean(np.std(p_l, axis=0)))
            if gy2 > gy1 and gx2 > gx1:
                c_inner_std[r, c] = float(np.std(gray[gy1:gy2, gx1:gx2]))

    bg_lab = _estimate_empty_cell_lab(c_lab, c_inner_std)

    rows: list[tuple[int, ...]] = []
    bb, noisy = 0, 0
    for r in range(8):
        rv: list[int] = []
        for c in range(8):
            _, s_v, v_v = c_hsv[r, c]
            dist = float(np.linalg.norm(c_lab[r, c] - bg_lab))
            occ = 1 if (dist >= 25.0 or (dist >= 16.0 and c_inner_std[r, c] >= 18.0)) else 0
            if c_std[r, c] > 28.0 and v_v > 185.0 and s_v < 55.0:
                noisy += 1
            rv.append(occ)
            if occ:
                bb |= 1 << (r * 8 + c)
        rows.append(tuple(rv))
    return bb, tuple(rows), (noisy >= 3)


def extract_tray_pieces(frame: np.ndarray, cfg: CalibrationConfig) -> tuple[tuple[DetectedPiece, ...], bool]:
    h, w = frame.shape[:2]
    bx1, by1, bx2, by2 = norm_to_pixels(cfg.board_rect, w, h)
    tx1, ty1, tx2, ty2 = norm_to_pixels(cfg.tray_rect, w, h)
    pitch = max(((bx2 - bx1) / 8.0) * 0.48, 4.0)
    slot_w = max(tx2 - tx1, 3) / 3.0
    pieces: list[DetectedPiece] = []
    dragging = False

    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    for slot in range(3):
        sx1, sx2 = tx1 + int(round(slot * slot_w)), tx1 + int(round((slot + 1) * slot_w))
        mx = max(6, int(round((sx2 - sx1) * 0.06)))
        my = max(6, int(round((ty2 - ty1) * 0.06)))
        rx1, ry1, rx2, ry2 = max(0, sx1 + mx), max(0, ty1 + my), min(w, sx2 - mx), min(h, ty2 - my)
        if rx2 <= rx1 + 8 or ry2 <= ry1 + 8:
            continue

        roi = frame[ry1:ry2, rx1:rx2]
        r_lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        r_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        bg_lab = np.median(r_lab.reshape(-1, 3), axis=0)
        dist = np.linalg.norm(r_lab - bg_lab, axis=2)

        gx = cv2.Sobel(r_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(r_gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.GaussianBlur(cv2.magnitude(gx, gy), (5, 5), 0)

        mask = ((dist > 22.0) | ((dist > 12.0) & (grad > 24.0))).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        clean_mask = np.zeros_like(mask)
        min_area = int(0.32 * pitch * pitch)
        for lbl in range(1, num_labels):
            _, _, bw_c, bh_c, area = stats[lbl]
            if area >= min_area and min(bw_c, bh_c) >= pitch * 0.45:
                clean_mask[labels == lbl] = 255

        ys, xs = np.where(clean_mask > 0)
        if len(ys) == 0:
            continue

        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        if bw > pitch * 5.6 or bh > pitch * 5.6:
            dragging = True
            continue

        cols = max(1, min(5, int(round(bw / pitch))))
        rows = max(1, min(5, int(round(bh / pitch))))
        sub = clean_mask[y0:y1 + 1, x0:x1 + 1]
        cw, ch = bw / float(cols), bh / float(rows)

        mat = np.zeros((rows, cols), dtype=np.uint8)
        for r in range(rows):
            cy1 = int(round((r + 0.20) * ch))
            cy2 = max(cy1 + 1, int(round((r + 0.80) * ch)))
            for c in range(cols):
                cx1 = int(round((c + 0.20) * cw))
                cx2 = max(cx1 + 1, int(round((c + 0.80) * cw)))
                patch = sub[cy1:cy2, cx1:cx2]
                if patch.size > 0 and float(np.mean(patch > 0)) >= 0.38:
                    mat[r, c] = 1

        mys, mxs = np.where(mat > 0)
        if len(mys) > 0:
            trimmed = tuple(
                tuple(int(v) for v in row)
                for row in mat[int(mys.min()):int(mys.max()) + 1, int(mxs.min()):int(mxs.max()) + 1]
            )
            pieces.append(DetectedPiece(slot, trimmed, (rx1 + x0, ry1 + y0, rx1 + x1, ry1 + y1)))

    return tuple(pieces), dragging


def analyze_frame(frame: np.ndarray, cfg: CalibrationConfig) -> GameObservation:
    bb, grid, anim = extract_board_state(frame, cfg)
    pieces, drag = extract_tray_pieces(frame, cfg)
    scr = extract_score_value(frame, cfg)
    return GameObservation(bb, grid, pieces, scr, anim or drag)


def draw_calibration_overlay(frame: np.ndarray, cfg: CalibrationConfig) -> np.ndarray:
    vis = frame.copy()
    h, w = vis.shape[:2]
    bx1, by1, bx2, by2 = norm_to_pixels(cfg.board_rect, w, h)
    cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 230, 118), 3)
    bw, bh = max(bx2 - bx1, 1), max(by2 - by1, 1)
    for i in range(1, 8):
        gx, gy = bx1 + int(round(i * bw / 8.0)), by1 + int(round(i * bh / 8.0))
        cv2.line(vis, (gx, by1), (gx, by2), (0, 230, 118), 1)
        cv2.line(vis, (bx1, gy), (bx2, gy), (0, 230, 118), 1)
    for r in range(8):
        cy = by1 + int(round((r + 0.5) * bh / 8.0))
        for c in range(8):
            cx = bx1 + int(round((c + 0.5) * bw / 8.0))
            cv2.circle(vis, (cx, cy), 3, (0, 255, 255), -1)
    tx1, ty1, tx2, ty2 = norm_to_pixels(cfg.tray_rect, w, h)
    cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), (255, 170, 0), 3)
    for s in range(1, 3):
        sx = tx1 + int(round(s * max(tx2 - tx1, 1) / 3.0))
        cv2.line(vis, (sx, ty1), (sx, ty2), (255, 170, 0), 1)
    if cfg.score_rect is not None:
        sx1, sy1, sx2, sy2 = norm_to_pixels(cfg.score_rect, w, h)
        cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (0, 220, 255), 2)
    return vis


def run_interactive_calibration(
    get_fresh_frame: Callable[[], Optional[np.ndarray]],
    config_path: Path = DEFAULT_CONFIG_PATH,
    max_display_height: int = 740,
) -> Optional[CalibrationConfig]:
    raw = get_fresh_frame()
    if raw is None:
        return None
    win = "Calibracion Block Blast (iPhone 16)"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    step, dragging = 0, False
    boxes: list[Optional[tuple[int, int, int, int]]] = [None, None, None]
    p0 = p1 = (0, 0)
    scale = min(1.0, max_display_height / float(raw.shape[0]))

    def on_mouse(event, x, y, flags, param):
        nonlocal dragging, p0, p1
        h, w = raw.shape[:2]
        ox, oy = max(0, min(w - 1, int(round(x / scale)))), max(0, min(h - 1, int(round(y / scale))))
        if event == cv2.EVENT_LBUTTONDOWN:
            dragging, p0, p1 = True, (ox, oy), (ox, oy)
        elif event == cv2.EVENT_MOUSEMOVE and dragging:
            p1 = (ox, oy)
        elif event == cv2.EVENT_LBUTTONUP and dragging:
            dragging, p1 = False, (ox, oy)
            x1, x2 = sorted((p0[0], p1[0]))
            y1, y2 = sorted((p0[1], p1[1]))
            if (x2 - x1) >= 12 and (y2 - y1) >= 10:
                boxes[step] = (x1, y1, x2, y2)

    cv2.setMouseCallback(win, on_mouse)
    saved: Optional[CalibrationConfig] = None
    while True:
        canvas = raw.copy()
        h, w = canvas.shape[:2]
        cur = (min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1])) if dragging else None
        for idx, col in ((0, (0, 230, 118)), (1, (255, 170, 0)), (2, (0, 220, 255))):
            b = cur if (step == idx and cur is not None) else boxes[idx]
            if b is not None:
                cv2.rectangle(canvas, (b[0], b[1]), (b[2], b[3]), col, 3)
        dw, dh = int(round(w * scale)), int(round(h * scale))
        disp = cv2.resize(canvas, (dw, dh), interpolation=cv2.INTER_AREA)
        cv2.rectangle(disp, (0, 0), (dw, 76), (20, 20, 24), -1)
        if step == 0:
            msg, col = "PASO 1/3: Arrastra sobre TABLERO 8x8", (0, 230, 118)
        elif step == 1:
            msg, col = "PASO 2/3: Arrastra sobre BANDEJA 3 PIEZAS", (255, 170, 0)
        else:
            msg, col = "PASO 3/3: Rectangulo PUNTUACION (o [S] omitir)", (0, 220, 255)
        cv2.putText(disp, msg, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)
        cv2.putText(disp, "[ENTER] Confirmar | [S] Omitir pts | [Z] Deshacer | [ESC] Salir", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.imshow(win, disp)
        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        elif key in (ord("r"), ord("R")):
            nf = get_fresh_frame()
            if nf is not None:
                raw = nf
                scale = min(1.0, max_display_height / float(raw.shape[0]))
        elif key in (ord("z"), ord("Z"), 8):
            if boxes[step] is not None:
                boxes[step] = None
            elif step > 0:
                step -= 1
                boxes[step] = None
        elif key in (ord("s"), ord("S")) and step == 2:
            br, tr = boxes[0], boxes[1]
            assert br is not None and tr is not None
            saved = CalibrationConfig((br[0]/w, br[1]/h, br[2]/w, br[3]/h), (tr[0]/w, tr[1]/h, tr[2]/w, tr[3]/h), None, w, h)
            save_calibration(saved, config_path)
            break
        elif key in (13, 32) and boxes[step] is not None:
            if step < 2:
                step += 1
            else:
                br, tr, sr = boxes[0], boxes[1], boxes[2]
                assert br is not None and tr is not None and sr is not None
                saved = CalibrationConfig(
                    (br[0]/w, br[1]/h, br[2]/w, br[3]/h),
                    (tr[0]/w, tr[1]/h, tr[2]/w, tr[3]/h),
                    (sr[0]/w, sr[1]/h, sr[2]/w, sr[3]/h),
                    w,
                    h,
                )
                save_calibration(saved, config_path)
                break
    cv2.destroyWindow(win)
    return saved
