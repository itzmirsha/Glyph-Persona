import os, sys, json, math
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

# The source photo is personal and is NOT stored in this repository.
# Keep it anywhere private on your machine and pass its path in:
#   python tools/build_portrait_data.py "C:/path/to/your_photo.png"
# (or set the PORTRAIT_IMAGE environment variable).
# Only the generated portrait-data.js is committed.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, '..'))
IMG_PATH = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('PORTRAIT_IMAGE')
if not IMG_PATH or not os.path.isfile(IMG_PATH):
    sys.exit('Usage: python tools/build_portrait_data.py <path-to-photo>  (photo not found: %r)' % IMG_PATH)
IMG_PATH = os.path.abspath(IMG_PATH)
if os.path.commonpath([IMG_PATH, REPO_ROOT]) == REPO_ROOT:
    print('WARNING: the photo is inside the repository folder. Move it elsewhere so it is never committed.')

# Diagnostic previews contain the photo too, so they are written next to the photo, outside the repo.
SCRATCH_DIR = os.path.join(os.path.dirname(IMG_PATH), 'previews')
OUT_JS = os.path.join(REPO_ROOT, 'portrait-data.js')
os.makedirs(SCRATCH_DIR, exist_ok=True)

COLS = 220
ROWS = 92
W, H = 1024, 576
CW = W / COLS
CH = H / ROWS

# Region IDs
R_HAIR = 1
R_FACE = 2
R_EYE_L = 3
R_EYE_R = 4
R_BINDI = 5   # unused for this portrait (kept for engine compatibility)
R_HAND = 6    # unused for this portrait (kept for engine compatibility)
R_BODY = 7

# -----------------------------------------------------------------------------
# Placement of the (portrait-orientation) photo inside the 1024x576 stage.
# The engine expects the subject on the right ~70% of the stage with black space
# on the left, so the photo is scaled and positioned to match that framing.
# stage = photo * S + (OX, OY)
# -----------------------------------------------------------------------------
S = 0.55
OX = 382.7
OY = -22.0

def T(pts):
    return [(x * S + OX, y * S + OY) for (x, y) in pts]

# Polygons traced on the source photo (1086x1448 pixel coordinates)
# Whole subject silhouette (hair + head + neck + shirt); everything outside is background.
SILHOUETTE_PHOTO = [
    (480, 52), (560, 58), (640, 90), (720, 135), (790, 185), (835, 240),
    (820, 295), (805, 345), (785, 400), (765, 445), (778, 520), (770, 585),
    (745, 618), (728, 625), (736, 700), (745, 750), (800, 768), (880, 788),
    (980, 800), (1086, 825), (1086, 1448), (0, 1448), (0, 1000), (100, 950),
    (200, 912), (300, 862), (350, 820), (318, 735), (290, 668), (262, 645),
    (248, 565), (252, 515), (240, 485), (200, 425), (178, 350), (185, 275),
    (215, 212), (268, 160), (330, 110), (400, 70),
]

FACE_PHOTO = [
    (284, 455), (322, 398), (420, 332), (520, 308), (620, 318), (682, 352),
    (712, 450), (738, 455), (770, 472), (778, 530), (766, 590), (736, 616),
    (718, 625), (712, 700), (680, 760), (620, 822), (540, 872), (480, 874),
    (420, 842), (370, 782), (320, 712), (300, 662), (275, 656), (255, 600),
    (250, 530), (262, 505), (282, 505),
]

# Neck + chest skin + shirt
BODY_PHOTO = [
    (350, 790), (420, 852), (480, 882), (560, 872), (640, 812), (714, 728),
    (745, 760), (800, 770), (880, 790), (980, 802), (1086, 826), (1086, 1448),
    (0, 1448), (0, 1000), (100, 950), (200, 912), (300, 862), (340, 828),
]

SILHOUETTE = T(SILHOUETTE_PHOTO)
FACE_POLY = T(FACE_PHOTO)
BODY_POLY = T(BODY_PHOTO)

# Exact polygon helper
def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside

def dist_to_poly_edges(x, y, poly):
    min_d = 1e9
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            d = math.hypot(x - x1, y - y1)
        else:
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
            d = math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
        if d < min_d:
            min_d = d
    return min_d

# Eye definitions (almond apertures), measured on the photo then mapped to stage.
# Viewer's LEFT eye: photo x 347..442, y 487..515
# Viewer's RIGHT eye: photo x 530..625, y 467..497
def make_eye(cx, cy, rx, ry, tilt, ix, iy):
    return {'cx': cx * S + OX, 'cy': cy * S + OY, 'rx': rx * S, 'ry': ry * S,
            'tilt': tilt, 'iris_x': ix * S + OX, 'iris_y': iy * S + OY}

EYE_L = make_eye(395.0, 501.0, 50.0, 17.0, 0.04, 382.0, 502.0)
EYE_R = make_eye(578.0, 482.0, 50.0, 17.0, -0.05, 577.0, 480.0)

# Face focus point for the cinematic zoom (between eyes and mouth)
FACE_CENTER_PHOTO = (490.0, 580.0)

def eye_local_coords(x, y, eye):
    dx = x - eye['cx']
    dy = y - eye['cy']
    ct, st = math.cos(eye['tilt']), math.sin(eye['tilt'])
    rx_p = dx * ct + dy * st
    ry_p = -dx * st + dy * ct
    u = rx_p / eye['rx']
    v = ry_p / eye['ry']
    # Almond shape boundary: |v| <= (1 - u^2)^0.72
    if abs(u) >= 1.0:
        return None
    max_v = (1.0 - u * u) ** 0.70
    if abs(v) <= max_v:
        # Normalize v to [-1, 1] inside almond vertical span
        return (u, v / (max_v + 1e-6), max_v)
    return None

# -----------------------------------------------------------------------------
# Compose the stage image: scaled photo on black, background masked out.
# -----------------------------------------------------------------------------
photo = Image.open(IMG_PATH).convert('RGB')
pw, ph = photo.size
scaled = photo.resize((int(round(pw * S)), int(round(ph * S))), Image.LANCZOS)

stage_rgb = Image.new('RGB', (W, H), (0, 0, 0))
stage_rgb.paste(scaled, (int(round(OX)), int(round(OY))))

# Feathered silhouette mask removes the bokeh background
mask = Image.new('L', (W, H), 0)
ImageDraw.Draw(mask).polygon(SILHOUETTE, fill=255)
mask = mask.filter(ImageFilter.GaussianBlur(radius=3.0))
# Soft fade on the photo's left/right edges so the shirt doesn't end in a hard cut
edge = np.ones((H, W), dtype=float)
xs = np.arange(W, dtype=float)
left_edge, right_edge = OX, OX + pw * S
fade = np.clip((xs - left_edge) / 40.0, 0, 1) * np.clip((right_edge - xs) / 40.0, 0, 1)
edge *= fade[None, :]

gray = np.array(stage_rgb.convert('L'), dtype=float)
gray *= (np.array(mask, dtype=float) / 255.0) * edge

# Local contrast boost so eyes, brows, nose and smile read clearly in ASCII
img = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), 'L')
img = img.filter(ImageFilter.UnsharpMask(radius=5, percent=140, threshold=2))
gray = np.array(img, dtype=float)
# Tone curve: compress bright skin so it doesn't saturate into a flat block of '$'
gray = 255.0 * (gray / 255.0) ** 1.25
img = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), 'L')
img.save(os.path.join(SCRATCH_DIR, 'stage_gray.png'))
smooth = img.filter(ImageFilter.GaussianBlur(radius=1.7))
raw_arr = np.array(img, dtype=float)
sm_arr = np.array(smooth, dtype=float)

# Rich ASCII density ramp matching reference aesthetic
RAMP = " .,:;-~=+*!?#%@08&$"

cells = []
mask_img = stage_rgb.copy()
mdraw = ImageDraw.Draw(mask_img)

# Preview render
prev = Image.new('RGB', (1280, 720), (0, 0, 0))
pdraw = ImageDraw.Draw(prev)
font = None
for fp in ('/System/Library/Fonts/Menlo.ttc', 'C:/Windows/Fonts/consola.ttf', 'DejaVuSansMono.ttf'):
    try:
        font = ImageFont.truetype(fp, int(720 / ROWS * 1.08))
        break
    except Exception:
        pass
if font is None:
    font = ImageFont.load_default()
sx_p, sy_p = 1280 / COLS, 720 / ROWS

region_counts = {1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:0}
crown_y = min(p[1] for p in FACE_POLY) + 10  # stage y of hairline

for r in range(ROWS):
    y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
    cy = (r + 0.5) * CH
    for c in range(COLS):
        x0, x1 = int(c * CW), max(int(c * CW) + 1, int((c + 1) * CW))
        cx = (c + 0.5) * CW

        val_sm = sm_arr[y0:y1, x0:x1].mean()
        val_raw = raw_arr[y0:y1, x0:x1].mean()
        val_p90 = np.percentile(raw_arr[y0:y1, x0:x1], 90)
        raw_v = 0.50 * val_sm + 0.35 * val_raw + 0.15 * val_p90

        el = eye_local_coords(cx, cy, EYE_L)
        er = eye_local_coords(cx, cy, EYE_R)

        region = R_HAIR
        extra = {}

        if el is not None:
            region = R_EYE_L
            extra = {'u': round(el[0], 3), 'v': round(el[1], 3), 'mv': round(el[2], 3)}
        elif er is not None:
            region = R_EYE_R
            extra = {'u': round(er[0], 3), 'v': round(er[1], 3), 'mv': round(er[2], 3)}
        elif point_in_poly(cx, cy, FACE_POLY):
            region = R_FACE
        elif point_in_poly(cx, cy, BODY_POLY):
            region = R_BODY
        elif point_in_poly(cx, cy, SILHOUETTE):
            region = R_HAIR
        else:
            continue  # background

        # Region-specific tone shaping
        if region == R_HAIR:
            # Lift dark curls so their glossy strands shine as flowing ASCII
            # Soft-knee lift: dark curls ~2x brighter, bright skin left untouched
            v = max(0.0, raw_v - 3.0)
            v = v + 1.0 * v * max(0.0, 1.0 - v / 90.0)
            v = min(255.0, (v / 255.0) ** 0.85 * 255.0) if v > 0 else 0.0
            threshold = 10.5
        elif region in (R_EYE_L, R_EYE_R):
            # Include EVERY cell inside the eye socket so blinking/tracking can animate pupils
            v = min(255.0, max(0.0, (raw_v - 6.0) * 1.34))
            threshold = -1.0
        elif region == R_BODY:
            v = max(0.0, raw_v - 3.0)
            v = min(255.0, (v + 0.6 * v * max(0.0, 1.0 - v / 80.0)) * 0.92)
            threshold = 11.0
        else:
            v = min(255.0, max(0.0, (raw_v - 10.0) * 1.10))
            threshold = 12.0

        if v < threshold:
            continue

        # Hair metadata: strand ID, zone, and anchor weight (0 near scalp/face, 1 on free ends)
        hw = 0.0
        hs = 0
        hz = 0
        if region == R_HAIR:
            d_face = dist_to_poly_edges(cx, cy, FACE_POLY)
            # Short curly hair: tips at the outer silhouette move most, roots stay anchored
            d_out = dist_to_poly_edges(cx, cy, SILHOUETTE)
            w_dist = min(1.0, d_face / 70.0)
            w_out = 1.0 - min(1.0, d_out / 45.0)
            hw = max(0.08, min(1.0, 0.30 * w_dist + 0.70 * (w_dist ** 0.65) * (0.45 + 0.55 * w_out)))

            # 0 = top crown, 1 = left side, 2 = right side
            mid_x = FACE_CENTER_PHOTO[0] * S + OX
            if cy < crown_y and abs(cx - mid_x) < 120:
                hz = 0
                hs = int((cx - (mid_x - 120)) / 30) % 8
            elif cx <= mid_x:
                hz = 1
                wave_shift = math.sin(cy * 0.02) * 16.0
                hs = int(((cx + wave_shift) - 450) / 24.0) % 10
            else:
                hz = 2
                wave_shift = math.sin(cy * 0.022 + 1.2) * 14.0
                hs = (10 + int(((cx - 650) + wave_shift) / 22.0)) % 16

            # Outer edge flag (drifting stray curls): neighbour 2 cells outward is background
            outer_c = max(0, c - 2) if cx < mid_x else min(COLS - 1, c + 2)
            ocx = (outer_c + 0.5) * CW
            ocy_up = cy - 2 * CH
            is_edge = 1 if (not point_in_poly(ocx, cy, SILHOUETTE) or
                            (cy < crown_y and not point_in_poly(cx, ocy_up, SILHOUETTE))) else 0
            extra['edge'] = is_edge

        idx = 0 if v < 10 else min(len(RAMP) - 1, max(1, int((v / 255.0) ** 0.90 * (len(RAMP) - 1))))
        lum = int(min(255, 0 if v < 10 else (50 + v * 0.82)))

        # Pack compactly: [c, r, idx, lum, region, hw_int(0..100), hs, hz, u_or_edge, v_or_0]
        if region in (R_EYE_L, R_EYE_R):
            u_int = int(round(extra['u'] * 100))
            v_int = int(round(extra['v'] * 100))
        else:
            u_int = extra.get('edge', 0)
            v_int = 0

        cells.append([c, r, idx, lum, region, int(round(hw * 100)), hs, hz, u_int, v_int])
        region_counts[region] += 1

        if idx > 0:
            pdraw.text((c * sx_p, r * sy_p), RAMP[idx], fill=(lum, lum, lum), font=font)

        colors = {
            R_HAIR: [(40, 140, 255), (0, 220, 220), (255, 120, 40)][hz] if hz < 3 else (0, 220, 220),
            R_FACE: (255, 200, 80),
            R_EYE_L: (80, 255, 110),
            R_EYE_R: (80, 255, 110),
            R_BODY: (170, 170, 170),
        }
        if idx > 0 or region in (R_EYE_L, R_EYE_R):
            mdraw.rectangle([x0, y0, x0 + 3, y0 + 4], fill=colors[region])

prev.save(os.path.join(SCRATCH_DIR, 'ascii_preview_tuned.png'))
mask_img.save(os.path.join(SCRATCH_DIR, 'mask_preview.png'))

payload = {
    'cols': COLS,
    'rows': ROWS,
    'srcW': W,
    'srcH': H,
    'ramp': RAMP,
    'faceCenter': [(FACE_CENTER_PHOTO[0] * S + OX) / W, (FACE_CENTER_PHOTO[1] * S + OY) / H],
    'eyes': {
        'left': {'cx': EYE_L['cx'] / W, 'cy': EYE_L['cy'] / H, 'rx': EYE_L['rx'] / W, 'ry': EYE_L['ry'] / H},
        'right': {'cx': EYE_R['cx'] / W, 'cy': EYE_R['cy'] / H, 'rx': EYE_R['rx'] / W, 'ry': EYE_R['ry'] / H},
    },
    'cells': cells
}

with open(OUT_JS, 'w') as f:
    f.write('// Auto-generated from reference ASCII portrait (220x92 grid)\n')
    f.write('window.PORTRAIT_DATA = ')
    json.dump(payload, f, separators=(',', ':'))
    f.write(';\n')

print('Total cells exported:', len(cells))
print('Region breakdown:', region_counts)
print('JS size (KB):', round(os.path.getsize(OUT_JS) / 1024, 1))
