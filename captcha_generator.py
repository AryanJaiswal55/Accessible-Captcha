# captcha_generator.py
import os, random, json, glob
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import numpy as np
import cv2

# =========================
# Config (tweak as needed)
# =========================
CHARSET      = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CAPTCHA_LEN  = 5
IMG_W, IMG_H = 160, 60

# Dataset sizes (increase for harder training)
# Recommended: 10_000 - 50_000 for robust models; default set to 20k/4k here
N_TRAIN = 20000
N_VAL   = 4000

# Start with EASY_MODE True for a quick run; set to False for final dataset generation
EASY_MODE = False

# Distortion / noise probabilities (used if EASY_MODE=False)
BLUR_PROB    = 0.40
WARP_PROB    = 0.95
NOISE_PROB   = 0.95
ROTATE_PROB  = 0.40
AFFINE_PROB  = 0.60
OCCLUDE_PROB = 0.45
LINE_COUNT   = (1, 4)   # random lines
FONT_SIZE    = (26, 36) # font size range
X_STEP       = (20, 30)
Y_JITTER     = (3, 20)

# -------------------------
# Font discovery (Windows)
# -------------------------
def find_fonts():
    search_dirs = [
        r"C:\Windows\Fonts",
        r"C:\Windows\fonts",
    ]
    names = ["arial", "calibri", "times", "times new roman", "verdana", "consola", "tahoma"]
    exts  = ["ttf", "ttc", "otf"]

    found = []
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for name in names:
            for ext in exts:
                found.extend(glob.glob(os.path.join(d, f"*{name}*.{ext}")))
    uniq = []
    seen = set()
    for f in found:
        if f.lower() not in seen:
            uniq.append(f)
            seen.add(f.lower())
    return uniq

FONTS = find_fonts()
if not FONTS:
    # fallback: try current folder for any ttf
    FONTS = glob.glob("*.ttf")
assert FONTS, "No fonts found. Add some TTF paths manually or install common Windows fonts."

# -------------------------
# Helpers
# -------------------------
def rand_text(n=CAPTCHA_LEN):
    return "".join(random.choice(CHARSET) for _ in range(n))

def random_affine_cv(img_np):
    h, w = img_np.shape[:2]
    angle = random.uniform(-12, 12)
    scale = random.uniform(0.92, 1.08)
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, scale)
    pts1 = np.float32([[0,0],[w-1,0],[0,h-1]])
    dx = int(w * random.uniform(-0.06, 0.06))
    dy = int(h * random.uniform(-0.06, 0.06))
    pts2 = np.float32([[dx,dy],[w-1-dx,dy],[dx,h-1-dy]])
    A = cv2.getAffineTransform(pts1, pts2)
    a = cv2.warpAffine(img_np, M, (w,h), borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(a, A, (w,h), borderMode=cv2.BORDER_REPLICATE)
    return a

def perspective_warp(img):
    a = np.array(img)
    h, w = a.shape[:2]
    src = np.float32([[0,0],[w-1,0],[0,h-1],[w-1,h-1]])
    dx, dy = w*0.10, h*0.22
    dst = np.float32([
        [random.uniform(0,dx),           random.uniform(0,dy)],
        [w-1-random.uniform(0,dx),       random.uniform(0,dy)],
        [random.uniform(0,dx),           h-1-random.uniform(0,dy)],
        [w-1-random.uniform(0,dx),       h-1-random.uniform(0,dy)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    a = cv2.warpPerspective(a, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(a)

def add_noise(img):
    a = np.array(img)
    h, w = a.shape[:2]

    # random lines
    for _ in range(random.randint(LINE_COUNT[0], LINE_COUNT[1])):
        x1,y1 = random.randint(0,w-1), random.randint(0,h-1)
        x2,y2 = random.randint(0,w-1), random.randint(0,h-1)
        color = (random.randint(0,160),)*3
        cv2.line(a, (x1,y1), (x2,y2), color, random.randint(1,2))

    # speckle
    noise = np.random.randint(0,60,(h,w,1),dtype=np.uint8)
    a = cv2.add(a, np.concatenate([noise,noise,noise],axis=2))

    # occasional blur spot
    if random.random() < 0.15:
        k = random.choice([3,5])
        a = cv2.GaussianBlur(a, (k,k), 0)

    return Image.fromarray(a)

def occlude(img):
    a = np.array(img)
    h,w = a.shape[:2]
    for _ in range(random.randint(1,2)):
        rw = random.randint(int(w*0.06), int(w*0.28))
        rh = random.randint(int(h*0.06), int(h*0.25))
        x = random.randint(0, w-rw)
        y = random.randint(0, h-rh)
        color = random.randint(200,255)
        a[y:y+rh, x:x+rw] = color
    return Image.fromarray(a)

def jitter_color_contrast(img):
    enh = ImageEnhance.Brightness(img)
    img = enh.enhance(random.uniform(0.85, 1.15))
    enh = ImageEnhance.Contrast(img)
    img = enh.enhance(random.uniform(0.80, 1.30))
    return img

def render_clean(text):
    img = Image.new("RGB", (IMG_W, IMG_H), (255,255,255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(random.choice(FONTS), 32)
    x = 12
    for ch in text:
        y = 12
        draw.text((x, y), ch, font=font, fill=(0,0,0))
        x += 26
    return img

def render_hard(text):
    img = Image.new("RGB", (IMG_W, IMG_H), (255,255,255))
    draw = ImageDraw.Draw(img)
    fsize = random.randint(FONT_SIZE[0], FONT_SIZE[1])
    font = ImageFont.truetype(random.choice(FONTS), fsize)

    x = random.randint(8, 14)
    for ch in text:
        y = random.randint(Y_JITTER[0], Y_JITTER[1])
        draw.text((x, y), ch, font=font, fill=(0,0,0))
        x += random.randint(X_STEP[0], X_STEP[1])

    if random.random() < ROTATE_PROB:
        ang = random.uniform(-10, 10)
        img = img.rotate(ang, resample=Image.BILINEAR, expand=False, fillcolor=(255,255,255))

    img = jitter_color_contrast(img)

    if random.random() < AFFINE_PROB:
        a = np.array(img)
        a = random_affine_cv(a)
        img = Image.fromarray(a)

    if random.random() < WARP_PROB:
        img = perspective_warp(img)

    if random.random() < BLUR_PROB:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3,1.2)))

    if random.random() < NOISE_PROB:
        img = add_noise(img)

    if random.random() < OCCLUDE_PROB:
        img = occlude(img)

    if random.random() < 0.2:
        img = img.filter(ImageFilter.MedianFilter(size=3))
    return img

def render(text):
    if EASY_MODE:
        return render_clean(text)
    else:
        return render_hard(text)

# -------------------------
# Generate dataset
# -------------------------
def generate_split(outdir="data_captcha", n_train=N_TRAIN, n_val=N_VAL):
    os.makedirs(outdir, exist_ok=True)
    for split, N in [("train", n_train), ("val", n_val)]:
        d = os.path.join(outdir, split)
        os.makedirs(d, exist_ok=True)
        ann = []
        for i in range(N):
            txt = rand_text()
            im  = render(txt)
            fn  = f"{i:06d}_{txt}.png"
            im.save(os.path.join(d, fn))
            ann.append({"file": fn, "text": txt})
        with open(os.path.join(d, "labels.json"), "w") as f:
            json.dump(ann, f)
        print(f"{split}: {N} samples written to {d}  | EASY_MODE={EASY_MODE}")

if __name__ == "__main__":
    generate_split()
