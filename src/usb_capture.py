from __future__ import annotations

import asyncio
import ctypes
import inspect
import threading
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class CaptureStatus:
    connected: bool = False
    state: str = "INICIALIZANDO"
    detail: str = "Esperando conexion USB con el iPhone 16..."
    device_name: str = ""
    ios_version: str = ""
    fps: float = 0.0
    latency_ms: float = 0.0


async def _maybe_await(value):
    if inspect.isawaitable(value):
        return await value
    return value


async def _enter_service(stack: AsyncExitStack, obj):
    if hasattr(obj, "__aenter__"):
        return await stack.enter_async_context(obj)
    if hasattr(obj, "connect") and callable(obj.connect):
        await _maybe_await(obj.connect())
    return obj


def _decode_png_frame(png_bytes: bytes, downsample: int) -> Optional[np.ndarray]:
    buf = np.frombuffer(png_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if frame is None:
        return None
    if downsample > 1:
        frame = np.ascontiguousarray(frame[::downsample, ::downsample])
    return frame


async def _async_usb_diagnostics() -> tuple[bool, list[str]]:
    report: list[str] = []
    ok_all = True
    try:
        from pymobiledevice3.usbmux import list_devices
        devices = await _maybe_await(list_devices())
        usb_devices = [d for d in devices if getattr(d, "is_usb", True)]
        if not usb_devices:
            return False, ["[ERROR] USB / usbmux: No se detecta ningun iPhone por cable USB."]
        udid = usb_devices[0].serial
        report.append(f"[OK] USB / usbmux: Dispositivo detectado por cable (UDID: {udid}).")
    except Exception as exc:
        return False, [f"[ERROR] USB / usbmux: No se pudo consultar usbmuxd ({exc})."]

    try:
        from pymobiledevice3.lockdown import create_using_usbmux
        lockdown = await _maybe_await(create_using_usbmux(serial=udid))
        all_vals = getattr(lockdown, "all_values", {}) or {}
        dev_name = all_vals.get("DeviceName", "iPhone 16")
        ios_ver = str(getattr(lockdown, "product_version", "desconocida"))
        dev_mode = getattr(lockdown, "developer_mode_status", None)
        if callable(dev_mode):
            dev_mode = await _maybe_await(dev_mode())
        report.append(f"[OK] Emparejamiento: {dev_name} (iOS {ios_ver}) emparejado correctamente.")
        if dev_mode is False:
            ok_all = False
            report.append("[ERROR] Modo Desarrollador: DESACTIVADO en el iPhone.")
        elif dev_mode is True:
            report.append("[OK] Modo Desarrollador: Activado en el iPhone.")
    except Exception as exc:
        return False, [f"[ERROR] Lockdown: No se pudo abrir sesion con el iPhone ({exc})."]

    try:
        from pymobiledevice3.tunneld.api import get_tunneld_devices
        try:
            from pymobiledevice3.services.dvt.instruments.dvt_provider import DvtProvider as DvtSession
        except ImportError:
            try:
                from pymobiledevice3.services.dvt.dvt_provider import DvtProvider as DvtSession
            except ImportError:
                from pymobiledevice3.services.dvt.dvt_secure_socket_proxy import (
                    DvtSecureSocketProxyService as DvtSession,
                )
        from pymobiledevice3.services.dvt.instruments.screenshot import Screenshot

        rsds = await _maybe_await(get_tunneld_devices())
        if not rsds:
            return False, ["[ERROR] Tunel tunneld: No hay tunel activo para el iPhone."]
        rsd = next((r for r in rsds if getattr(r, "udid", None) == udid), rsds[0])
        for other in rsds:
            if other is not rsd:
                try:
                    await _maybe_await(other.close())
                except Exception:
                    pass
        async with AsyncExitStack() as stack:
            rsd = await _enter_service(stack, rsd)
            dvt = await _enter_service(stack, DvtSession(rsd))
            screenshot_svc = await _enter_service(stack, Screenshot(dvt))
            png_bytes = await _maybe_await(screenshot_svc.get_screenshot())
            if not png_bytes:
                raise RuntimeError("El iPhone devolvio 0 bytes de imagen.")
            report.append(f"[OK] Tunel tunneld y captura DVT: Activos ({len(png_bytes)} bytes).")
    except Exception as exc:
        ok_all = False
        report.append(f"[ERROR] Tunel tunneld / DVT: Fallo ({exc}).")
    return ok_all, report


def run_usb_diagnostics() -> tuple[bool, list[str]]:
    return asyncio.run(_async_usb_diagnostics())
class IPhoneUSBCapture:
    def __init__(
        self,
        reconnect_delay: float = 1.0,
        downsample: int = 2,
        window_title: Optional[str] = None,
        target_fps: int = 60,
    ) -> None:
        self.reconnect_delay = reconnect_delay
        self.downsample = max(1, downsample)
        self.window_title = window_title.strip() if window_title else None
        self.target_fps = max(10, min(120, target_fps))
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._status = CaptureStatus()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        target = self._window_capture_loop if self.window_title else self._thread_entry
        self._thread = threading.Thread(target=target, name="IPhoneCaptureThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)

    def get_frame(self) -> tuple[Optional[np.ndarray], int]:
        with self._lock:
            return (self._latest_frame.copy(), self._frame_id) if self._latest_frame is not None else (None, self._frame_id)

    def get_frame_if_newer(self, last_id: int) -> tuple[Optional[np.ndarray], int]:
        with self._lock:
            if self._latest_frame is None or self._frame_id == last_id:
                return None, self._frame_id
            return self._latest_frame.copy(), self._frame_id

    def get_status(self) -> CaptureStatus:
        with self._lock:
            return CaptureStatus(
                self._status.connected, self._status.state, self._status.detail,
                self._status.device_name, self._status.ios_version, self._status.fps, self._status.latency_ms,
            )

    def _set_status(self, *, connected: bool, state: str, detail: str, device_name: Optional[str] = None, ios_version: Optional[str] = None, fps: Optional[float] = None, latency_ms: Optional[float] = None) -> None:
        with self._lock:
            self._status.connected = connected
            self._status.state = state
            self._status.detail = detail
            if device_name is not None: self._status.device_name = device_name
            if ios_version is not None: self._status.ios_version = ios_version
            if fps is not None: self._status.fps = fps
            if latency_ms is not None: self._status.latency_ms = latency_ms

    def _update_frame(self, frame: np.ndarray, fps: float, latency_ms: float) -> None:
        with self._lock:
            self._latest_frame = frame
            self._frame_id += 1
            self._status.connected = True
            self._status.state = "CONECTADO"
            self._status.detail = "Captura en vivo activa"
            self._status.fps = fps
            self._status.latency_ms = latency_ms

    def _find_window_hwnd(self, title_substr: str) -> int:
        user32 = ctypes.windll.user32
        found_hwnd = 0
        needles = [title_substr.lower()]
        if "uxplay" in needles[0] or "airplay" in needles[0]:
            needles.extend(["airplay video stream", "direct3d11", "uxplay"])

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def enum_cb(hwnd, _lparam):
            nonlocal found_hwnd
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            tl = buf.value.lower()
            if any(x in tl for x in ("block blast assistant", "powershell", "cmd.exe", "visual studio code")):
                return True
            if any(n in tl for n in needles):
                found_hwnd = int(hwnd)
                return False
            return True

        user32.EnumWindows(enum_cb, 0)
        return found_hwnd

    def _grab_window_bgr(self, hwnd: int) -> Optional[np.ndarray]:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32

        class RECT(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        rect = RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
            return None
        w, h = int(rect.right - rect.left), int(rect.bottom - rect.top)
        if w < 40 or h < 40:
            return None

        pt = POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt))
        scr_dc = user32.GetDC(0)
        if not scr_dc:
            return None
        mem_dc = gdi32.CreateCompatibleDC(scr_dc)
        bmp = gdi32.CreateCompatibleBitmap(scr_dc, w, h)
        old_obj = gdi32.SelectObject(mem_dc, bmp)
        gdi32.BitBlt(mem_dc, 0, 0, w, h, scr_dc, pt.x, pt.y, 0x00CC0020)

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                ("biPlanes", ctypes.c_uint16), ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_long), ("biYPelsPerMeter", ctypes.c_long),
                ("biClrUsed", ctypes.c_uint32), ("biClrImportant", ctypes.c_uint32),
            ]

        bmi = BITMAPINFOHEADER()
        bmi.biSize, bmi.biWidth, bmi.biHeight, bmi.biPlanes, bmi.biBitCount, bmi.biCompression = ctypes.sizeof(BITMAPINFOHEADER), w, -h, 1, 32, 0
        raw_buf = ctypes.create_string_buffer(w * h * 4)
        bits = gdi32.GetDIBits(mem_dc, bmp, 0, h, raw_buf, ctypes.byref(bmi), 0)
        gdi32.SelectObject(mem_dc, old_obj)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(0, scr_dc)
        if bits == 0:
            return None
        arr = np.frombuffer(raw_buf, dtype=np.uint8).reshape((h, w, 4))
        bgr = np.ascontiguousarray(arr[:, :, :3])
        return bgr

    def _window_capture_loop(self) -> None:
        title_q = self.window_title or ""
        min_period = 1.0 / float(self.target_fps)
        ema_fps = 0.0
        while self._running:
            hwnd = self._find_window_hwnd(title_q)
            if not hwnd:
                self._set_status(connected=False, state="BUSCANDO_VENTANA", detail=f"Buscando ventana '{title_q}'...", device_name=f"Ventana ({title_q})", fps=0.0)
                time.sleep(0.5)
                continue
            self._set_status(connected=True, state="CONECTADO", detail=f"Captura 60FPS ({title_q})", device_name=f"Mirror ({title_q})")
            while self._running:
                t0 = time.perf_counter()
                frame = self._grab_window_bgr(hwnd)
                if frame is None:
                    break
                grab_ms = (time.perf_counter() - t0) * 1000.0
                elapsed = time.perf_counter() - t0
                if elapsed < min_period:
                    time.sleep(min_period - elapsed)
                inst_fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
                ema_fps = inst_fps if ema_fps == 0.0 else (0.80 * ema_fps + 0.20 * inst_fps)
                self._update_frame(frame, fps=ema_fps, latency_ms=grab_ms)

    def _thread_entry(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._capture_loop())
        finally:
            loop.close()

    async def _capture_loop(self) -> None:
        from pymobiledevice3.lockdown import create_using_usbmux
        from pymobiledevice3.tunneld.api import get_tunneld_devices
        from pymobiledevice3.usbmux import list_devices
        try:
            from pymobiledevice3.services.dvt.instruments.dvt_provider import DvtProvider as DvtSession
        except ImportError:
            try:
                from pymobiledevice3.services.dvt.dvt_provider import DvtProvider as DvtSession
            except ImportError:
                from pymobiledevice3.services.dvt.dvt_secure_socket_proxy import DvtSecureSocketProxyService as DvtSession
        from pymobiledevice3.services.dvt.instruments.screenshot import Screenshot

        ds = self.downsample
        while self._running:
            try:
                self._set_status(connected=False, state="BUSCANDO_USB", detail="Buscando iPhone 16 por cable USB...")
                devices = await _maybe_await(list_devices())
                usb_devices = [d for d in devices if getattr(d, "is_usb", True)]
                if not usb_devices:
                    self._set_status(connected=False, state="SIN_USB", detail="Cable USB desconectado.")
                    await asyncio.sleep(self.reconnect_delay)
                    continue

                udid = usb_devices[0].serial
                lockdown = await _maybe_await(create_using_usbmux(serial=udid))
                all_vals = getattr(lockdown, "all_values", {}) or {}
                dev_name = all_vals.get("DeviceName", "iPhone 16")
                ios_ver = str(getattr(lockdown, "product_version", ""))

                rsds = await _maybe_await(get_tunneld_devices())
                if not rsds:
                    self._set_status(connected=False, state="SIN_TUNNELD", detail="Abre tunneld como Admin.", device_name=dev_name, ios_version=ios_ver)
                    await asyncio.sleep(self.reconnect_delay)
                    continue

                rsd = next((r for r in rsds if getattr(r, "udid", None) == udid), rsds[0])
                for other in rsds:
                    if other is not rsd:
                        try:
                            await _maybe_await(other.close())
                        except Exception:
                            pass

                async with AsyncExitStack() as stack:
                    rsd = await _enter_service(stack, rsd)
                    dvt = await _enter_service(stack, DvtSession(rsd))
                    screenshot_svc = await _enter_service(stack, Screenshot(dvt))
                    ema_fps = 0.0
                    while self._running:
                        t0 = time.perf_counter()
                        png_bytes = await _maybe_await(screenshot_svc.get_screenshot())
                        if not png_bytes:
                            raise RuntimeError("Captura vacia recibida.")
                        frame = _decode_png_frame(png_bytes, ds)
                        if frame is not None:
                            dt = max(time.perf_counter() - t0, 1e-6)
                            inst_fps = 1.0 / dt
                            ema_fps = inst_fps if ema_fps == 0.0 else (0.75 * ema_fps + 0.25 * inst_fps)
                            self._update_frame(frame, fps=ema_fps, latency_ms=dt * 1000.0)
            except Exception as exc:
                self._set_status(connected=False, state="RECONECTANDO", detail=f"Reintentando ({exc})...", fps=0.0)
                await asyncio.sleep(self.reconnect_delay)
