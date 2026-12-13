"""Typeset the PyBullet frames as a single IEEE column figure."""
from pathlib import Path
from math import atan2, cos, sin
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

HERE = Path(__file__).resolve().parents[1]
FRAMES = HERE / 'output' / 'execution'
OUT = HERE / 'output' / 'grasp-execution.pdf'
OUT.parent.mkdir(parents=True, exist_ok=True)
W, H = 81, 81 * 475 / 260
c = Canvas(str(OUT), pagesize=(252, H + 15))
c.setTitle('Three-finger grasp of a cube in PyBullet')
c.setAuthor('Grasp Trainer')
ink = HexColor('#192C39')
blue = HexColor('#10658A')


def arrow(x, y, u, v):
    """Draw the direction of motion over a captured frame."""
    theta = atan2(v-y, u-x)
    c.setStrokeColor(blue)
    c.setLineWidth(.95)
    c.line(x, y, u-2*cos(theta), v-2*sin(theta))
    c.setFillColor(blue)
    p = c.beginPath()
    p.moveTo(u, v)
    for t in [theta-.45, theta+.45]:
        p.lineTo(u-4.4*cos(t), v-4.4*sin(t))
    p.close()
    c.drawPath(p, fill=1, stroke=0)


for i, (name, title) in enumerate([('approach', '(a) Approach pose'),
                                   ('grasp', '(b) Grasp pose'),
                                   ('lift', '(c) Lift test')]):
    c.saveState()
    c.translate(i*85.5, 15)
    c.drawImage(str(FRAMES / (name+'.png')), 0, 0, width=W, height=H)
    c.setFillColor(ink)
    c.setFont('Helvetica-Bold', 8)
    c.drawCentredString(W/2, -11, title)
    c.setFont('Helvetica', 7.6)
    if i == 0:
        arrow(71, 52, 71, 29)
        c.drawRightString(78, 56, '10 cm')
    elif i == 1:
        arrow(5, 24, 21, 24)
        arrow(76, 24, 60, 24)
    else:
        arrow(40, 18, 40, 72)
        c.drawString(44, 49, '30 cm')
    c.restoreState()
c.save()
print(OUT)
