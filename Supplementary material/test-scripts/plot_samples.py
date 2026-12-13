"""Plot the noisy trials from sampling_check.py using the IEEE column width."""

import csv
import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

RESULTS = Path(__file__).resolve().parents[1] / "output"
CSV_PATH = RESULTS / "sampling-check.csv"
PDF_PATH = RESULTS / "grasp-samples.pdf"


def draw_chart(rows):
    """Plot approach directions and target offsets for Figure 3."""
    successes = sum(int(row["success_with_noise"]) for row in rows)
    c = Canvas(str(PDF_PATH), pagesize=(252, 151))
    c.setTitle("Sampled grasp directions and target positions | Three-finger hand and cube")

    def text(x, y, label, size=7.5, bold=False, align="middle"):
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.setFillColor(HexColor("#192C39"))
        draw = {"middle": c.drawCentredString, "right": c.drawRightString,
                "left": c.drawString}
        draw[align](x, y, label)

    def stroke(colour="#CBD4DA", width=0.5):
        c.setLineWidth(width)
        c.setStrokeColor(HexColor(colour))

    def marker(x, y, success, size=1.25):
        if success:
            c.setFillColor(HexColor("#096494"))
            c.circle(x, y, size * 1.07, stroke=0, fill=1)
        else:
            stroke("#B9551D", 0.6)
            c.line(x - size, y - size, x + size, y + size)
            c.line(x - size, y + size, x + size, y - size)

    left, right, mid = 58, 197, 83
    text(left, 141, "(a) Approach axis", 8.6, True)
    text(right, 141, "(b) Target position", 8.6, True)

    # Polar projection of the gripper axis. The outer ring is 45 degrees.
    stroke()
    for angle in range(0, 180, 45):
        dx = 48 * math.cos(math.radians(angle))
        dy = 48 * math.sin(math.radians(angle))
        c.line(left - dx, mid - dy, left + dx, mid + dy)
    for radius in (16, 32, 48):
        if radius == 48:
            stroke("#738793", 0.55)
        c.circle(left, mid, radius, fill=0, stroke=1)
    text(left, 18, "Tilt rings at 15°, 30° and 45°", 7.4)

    # Target offsets from the object centre, in millimetres.
    for offset in range(-40, 41, 20):
        stroke("#A1B2BD" if offset == 0 else "#DCE2E6", 0.43)
        c.line(right + offset, mid - 48, right + offset, mid + 48)
        c.line(right - 48, mid + offset, right + 48, mid + offset)
        text(right + offset, mid - 56, str(offset), 7)
        text(right - 51, mid + offset - 2.3, str(offset), 7, align="right")
    stroke("#738793", 0.55)
    c.rect(right - 48, mid - 48, 96, 96)
    text(right, 17, "x (mm)", 7.7)
    c.saveState()
    c.translate(127, 83)
    c.rotate(90)
    text(0, 0, "y (mm)", 7.7)
    c.restoreState()

    for row in sorted(rows, key=lambda item: item["success_with_noise"]):
        success = int(row["success_with_noise"])
        tilt = math.degrees(math.acos(float(row["axis_z"])))
        azimuth = math.atan2(float(row["axis_y"]), float(row["axis_x"]))
        radius = tilt * 48 / 45
        marker(left + radius * math.cos(azimuth),
               mid + radius * math.sin(azimuth), success)
        marker(right + float(row["x_mm"]), mid + float(row["y_mm"]), success)

    marker(60, 5, True, 1.8)
    text(66, 2.5, f"Successful ({successes})", 8, align="left")
    marker(144, 5, False, 1.8)
    text(150, 2.5, f"Failed ({len(rows) - successes})", 8, align="left")
    c.save()


if __name__ == "__main__":
    if not CSV_PATH.exists():
        raise SystemExit("Run sampling_check.py first to generate sampling-check.csv.")
    with CSV_PATH.open(newline="", encoding="utf-8") as source:
        draw_chart(list(csv.DictReader(source)))
    print(PDF_PATH)
