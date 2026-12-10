"""Figure 1: system architecture (editable source).

Writes evaluation/figures/fig1_system_diagram.svg, and with --export also the .pdf (vector) and a
.png preview, printed by headless Microsoft Edge at 180 mm wide (both columns of an IEEE A4 page).

    python evaluation/figures/src/fig1_system_diagram.py --export

Layout follows the system diagram doc (claude.ai artifact 26ckPeS9wMRyYGWgTcKK9f), re-flowed to
landscape. Facts are checked against README.md (Data flow, MQTT topics), the Technical Design
(Platform and stack, Sensor map), firmware/esp32/ and hub/.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
NAME = "fig1_system_diagram"
W, H = 872, 500          # viewBox units; 180 mm wide -> 0.206 mm per unit
WIDTH_MM = 180.0

INK, QUIET, EDGE, ACCENT, ZONE = "#1f2328", "#4b535c", "#6e7781", "#1f63d6", "#f3f5f8"
FONT = "Arial, Helvetica, sans-serif"
NAME_PX, LINE_PX = 12.5, 11.5   # 7.3 pt and 6.7 pt at 180 mm

parts: list[str] = []


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=LINE_PX, fill=QUIET, weight="normal", anchor="start"):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
                 f'text-anchor="{anchor}">{esc(s)}</text>')


def box(x, y, w, h, name, lines=(), main=False):
    fill = f'fill="{ACCENT}" fill-opacity="0.10"' if main else 'fill="#ffffff"'
    stroke = ACCENT if main else EDGE
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" {fill} stroke="{stroke}" '
                 f'stroke-width="{1.8 if main else 1.1}"/>')
    text(x + 10, y + 18, name, NAME_PX, INK, "bold")
    for i, s in enumerate(lines):
        text(x + 10, y + 34 + 15 * i, s, fill=INK if main else QUIET)


def zone(x, y, w, h, label):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{ZONE}" stroke="{EDGE}" '
                 f'stroke-width="0.9" stroke-dasharray="4 3"/>')
    text(x + 12, y + 17, label, LINE_PX, QUIET, "bold")


def path(d, blue=False, start=False, end=True):
    col, mk = (ACCENT, "a-acc") if blue else (EDGE, "a")
    m = (f' marker-start="url(#{mk})"' if start else "") + (f' marker-end="url(#{mk})"' if end else "")
    parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{1.6 if blue else 1.1}"{m}/>')


def build() -> str:
    parts.clear()
    # ---- zones
    text(16, 45, "Devices", LINE_PX, QUIET, "bold")
    zone(232, 28, 368, 404, "Orange Pi Zero3 hub (always on)")
    zone(616, 28, 248, 464, "Workstation (Windows)")

    # ---- devices column
    box(16, 56, 196, 48, "External APIs", ["Open-Meteo 15 min, NESO 30 min"])
    box(16, 114, 196, 48, "Tapo P110 \u00d7 2", ["Workstation and Levoit power"])
    box(16, 168, 196, 88, "ESP32-S3 node", ["8 \u00d7 LM75-type, 0.125 \u00b0C, 1 Hz",
                                             "I\u00b2C via PCA9548A mux", "IR LED, Levoit level loop"])
    box(16, 290, 196, 48, "Levoit tower fan", ["Levels 0\u201312, metered by a P110"])
    text(16, 372, "Levoit level loop (blue)", LINE_PX, ACCENT, "bold")
    for i, s in enumerate(["The P110 meters the Levoit's power; the",
                           "hub poller publishes it; the ESP32 maps",
                           "power to a level and presses IR until",
                           "it matches the command (18\u201340 s)."]):
        text(16, 389 + 15 * i, s, 10.5)

    # ---- hub
    box(246, 56, 170, 84, "Pollers", ["Tapo plugs, 1 Hz", "Weather + carbon,", "polled every 5 min"])
    box(432, 56, 154, 64, "Telegraf \u2192 InfluxDB 2", ["raw: 1 Hz, payload ts", "agg5s: 5 s means"])
    box(246, 172, 340, 80, "Mosquitto broker (MQTT 5)",
        ["TLS :8883 on the LAN, :1883 local; user + ACL per client",
         "Commands: cooling/fans/cmd \u2192 FanControl plugin,",
         "cooling/levoit/cmd \u2192 ESP32 (never device to device)"])
    box(246, 284, 170, 64, "Watchdog + backup", ["Silent source \u2192 ntfy alert",
                                                  "Nightly backup \u2192 workstation"])
    box(432, 284, 154, 64, "FastAPI + control panel", ["Port 8000, live state", "Job announcements"])
    box(432, 368, 154, 48, "Grafana", ["Overview dashboard, :3000"])

    # ---- workstation
    box(644, 56, 208, 48, "Telemetry", ["HWiNFO CSV + NVML, 1 Hz"])
    box(644, 114, 208, 64, "Scheduler (data collection)", ["Workload blocks; fan and", "Levoit commands"])
    box(644, 188, 208, 48, "cool_run job hook", ["Announces job class, timing"])
    box(644, 246, 208, 88, "Controller, every 5 s", ["EKF state estimate",
                                                      "MPC (CEM), 60 \u00d7 5 s horizon",
                                                      "Safety shield; model fit3_rc"], main=True)
    box(644, 344, 208, 64, "FanControl + plugin", ["Applies fan offsets; full", "cooling if cmd > 15 s old"])
    box(644, 432, 208, 48, "Case fans", ["Chassis, CPU cooler, GPU"])

    # ---- grey data paths
    path("M212 80H246")                              # APIs -> pollers
    path("M505 172V120")                             # broker -> Telegraf
    path("M586 88H594V316H586")                      # Influx -> FastAPI
    path("M594 316V392H586")                         # Influx -> Grafana
    path("M331 252V284")                             # broker -> watchdog
    path("M505 284V252")                             # FastAPI -> broker (jobs/announce)
    path("M586 212H630", start=True)                 # broker <-> workstation bus
    parts.append(f'<path d="M630 80V376" fill="none" stroke="{EDGE}" stroke-width="1.1"/>')
    path("M644 80H630")                              # telemetry out
    path("M644 146H630")                             # scheduler out
    path("M644 212H630")                             # cool_run out
    path("M644 290H630", start=True)                 # controller in/out
    path("M630 376H644")                             # plugin in
    path("M748 408V432")                             # plugin -> fans
    # ---- blue Levoit level loop
    path("M212 132H246", blue=True)                  # Tapo -> pollers
    path("M331 140V172", blue=True)                  # pollers -> broker
    path("M212 212H246", blue=True, start=True)      # ESP32 <-> broker
    path("M114 256V290", blue=True)                  # ESP32 -> Levoit (IR)
    text(120, 277, "IR", LINE_PX, ACCENT, "bold")
    path("M16 314H8V138H16", blue=True)              # Levoit -> its P110

    defs = (f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
            f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{EDGE}"/></marker>'
            f'<marker id="a-acc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" '
            f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{ACCENT}"/></marker></defs>')
    h_mm = WIDTH_MM * H / W
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{WIDTH_MM}mm" '
            f'height="{h_mm:.1f}mm" font-family="{FONT}">\n'
            f'<rect width="{W}" height="{H}" fill="#ffffff"/>\n{defs}\n' + "\n".join(parts) + "\n</svg>\n")


def edge_exe() -> str:
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"):
        if Path(p).exists():
            return p
    exe = shutil.which("msedge") or shutil.which("chrome") or shutil.which("chromium")
    if not exe:
        raise SystemExit("needs Microsoft Edge or Chrome for --export")
    return exe


def export(svg: str) -> None:
    h_mm = WIDTH_MM * H / W
    html = (f'<!doctype html><html><head><meta charset="utf-8"><style>@page{{size:{WIDTH_MM}mm {h_mm:.2f}mm;'
            f'margin:0}}html,body{{margin:0;padding:0;background:#fff}}svg{{display:block}}</style></head>'
            f'<body>{svg}</body></html>')
    with tempfile.TemporaryDirectory() as td:
        page = Path(td) / "fig.html"
        page.write_text(html, encoding="utf-8")
        common = [edge_exe(), "--headless=new", "--disable-gpu", "--no-first-run",
                  f"--user-data-dir={Path(td) / 'profile'}"]
        subprocess.run(common + ["--no-pdf-header-footer", f"--print-to-pdf={OUT / (NAME + '.pdf')}",
                                 page.as_uri()], check=True, capture_output=True, timeout=120)
        px_w = round(WIDTH_MM / 25.4 * 96)
        px_h = round(h_mm / 25.4 * 96)
        subprocess.run(common + ["--hide-scrollbars", "--force-device-scale-factor=3",
                                 f"--window-size={px_w},{px_h}", f"--screenshot={OUT / (NAME + '.png')}",
                                 page.as_uri()], check=True, capture_output=True, timeout=120)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--export", action="store_true", help="also write the PDF and PNG via headless Edge")
    a = ap.parse_args()
    svg = build()
    (OUT / f"{NAME}.svg").write_text(svg, encoding="utf-8")
    if a.export:
        export(svg)
    print("wrote", ", ".join(str(OUT / f"{NAME}.{e}") for e in (["svg", "pdf", "png"] if a.export else ["svg"])))


if __name__ == "__main__":
    main()
