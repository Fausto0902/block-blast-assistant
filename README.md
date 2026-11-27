# Block Blast Assistant (iPhone 16 USB + Computer Vision + C++ Bitboard Solver)

Asistente local en tiempo real para Block Blast en iPhone 16 mediante captura USB pipelined o ventana espejo a 60 FPS, vision artificial en memoria con OpenCV y motor de bitboards de 64 bits en C++ nativo.

## Arquitectura
- main.py: Bucle principal a baja latencia, ComboTracker y PlanExecutionTracker (paso a paso).
- src/usb_capture.py: Doble buffer pipelined USB DVT + captura Win32 a 60 FPS (--window).
- src/vision.py: Deteccion adaptativa LAB/relieve 3D, piezas, OCR y calibrador.
- src/solver_core.cpp / solver_core.dll: Motor C++ nativo con Zobrist y Expectimax.
- src/solver.py: Wrapper ctypes hacia solver_core.dll con fallback Python.

## Modos de Captura
- USB directo por cable (sin apps extra): python main.py
- Ventana espejo a 60 FPS (UxPlay / AirPlay / QuickTime): python main.py --window "iPhone"

## Hoja de Ruta de Mejoras (en orden)
- [x] 1. Control real de la ventana de 3 turnos del Combo (main.py + src/solver.py)
- [x] 2. Nucleo del solver en C++ nativo + Simulacion Expectimax sobre las 19 formas reales
- [x] 3. Guia paso a paso de un solo movimiento (sin solapamiento visual)
- [x] 4. Captura USB de alta tasa de refresco (doble buffer pipelined + modo espejo 60 FPS)
- [ ] 5. Estabilizacion avanzada del marcador OCR, alerta pre-soltar y audio local
