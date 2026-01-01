# app.py
import os
import io
import json
import time
import secrets
import random
import tempfile
import contextlib
import wave
import base64

from flask import Flask, render_template, request, session, redirect, url_for, flash, send_file, jsonify, render_template_string
from PIL import Image
import numpy as np
import pyttsx3

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-change-me")

# --------------------
# Simple math CAPTCHA (unchanged)
# --------------------
def generate_challenge():
    a = random.randint(2, 9)
    b = random.randint(1, 8)
    op = random.choice(["+", "-"])
    if op == "-" and b > a:
        a, b = b, a
    result = a + b if op == "+" else a - b
    q = f"What is {a} {('plus' if op == '+' else 'minus')} {b}?"
    return q, str(result)

@app.get("/")
def index():
    q, ans = generate_challenge()
    session["captcha_answer"] = ans
    session["captcha_text"] = q
    session["form_issued_at"] = time.time()
    session["form_token"] = secrets.token_urlsafe(16)
    return render_template("captcha.html", question=q, token=session["form_token"])

# --------------------
# Server-side TTS
# --------------------
def synthesize_tts_to_wav(text, out_path, rate_delta=0, voice_idx=None):
    engine = pyttsx3.init()
    base_rate = engine.getProperty("rate") or 200
    engine.setProperty("rate", max(120, min(240, base_rate + rate_delta)))
    if voice_idx is not None:
        voices = engine.getProperty("voices") or []
        if 0 <= voice_idx < len(voices):
            engine.setProperty("voice", voices[voice_idx].id)
    engine.save_to_file(text, out_path)
    engine.runAndWait()

def wav_clarity_score(path):
    with contextlib.closing(wave.open(path, 'rb')) as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        fr = wf.getframerate()
        n_frames = wf.getnframes()
        duration = n_frames / float(fr) if fr else 0.0
        frames = wf.readframes(n_frames)
    if sampwidth == 2:
        data = np.frombuffer(frames, dtype=np.int16)
    elif sampwidth == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.int16) - 128) * 256
    else:
        data = np.frombuffer(frames, dtype=np.int16)
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1).astype(np.int16)
    data_f = data.astype(np.float32) / 32768.0
    abs_data = np.abs(data_f)
    rms = float(np.sqrt(np.mean(data_f ** 2)) + 1e-9)
    clip_ratio = float(np.mean(abs_data > 0.98))
    silence_ratio = float(np.mean(abs_data < 0.01))
    score = 1.0
    if not (0.8 <= duration <= 5.0): score -= 0.4
    if rms < 0.01: score -= 0.4
    elif rms > 0.4: score -= 0.2
    if clip_ratio > 0.02: score -= 0.4
    if silence_ratio > 0.9: score -= 0.4
    score = max(0.0, min(1.0, score))
    return score, {"duration": duration, "rms": rms, "clip_ratio": clip_ratio, "silence_ratio": silence_ratio}

@app.get("/audio")
def audio():
    q = session.get("captcha_text")
    if not q:
        return redirect(url_for("index"))
    tries = [
        {"rate_delta": 0, "voice_idx": None},
        {"rate_delta": -15, "voice_idx": None},
        {"rate_delta": +15, "voice_idx": None},
        {"rate_delta": 0, "voice_idx": 1},
    ]
    best_file = None
    best_score = -1.0
    for cfg in tries:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tf:
            tmp_path = tf.name
        try:
            synthesize_tts_to_wav(q, tmp_path, rate_delta=cfg["rate_delta"], voice_idx=cfg["voice_idx"])
            score, det = wav_clarity_score(tmp_path)
            app.logger.info(f"[audio] try {cfg} -> score={score:.3f} details={det}")
            if score > best_score:
                if best_file and os.path.exists(best_file):
                    try: os.remove(best_file)
                    except Exception: pass
                best_file, best_score = tmp_path, score
            else:
                try: os.remove(tmp_path)
                except Exception: pass
            if score >= 0.8:
                return send_file(tmp_path, mimetype="audio/wav", as_attachment=False, download_name="captcha.wav")
        except Exception as e:
            app.logger.exception("audio generation error")
            try: os.remove(tmp_path)
            except Exception: pass
    if best_file and os.path.exists(best_file):
        return send_file(best_file, mimetype="audio/wav", as_attachment=False, download_name="captcha.wav")
    flash("Could not generate audio right now. Please try again.", "error")
    return redirect(url_for("index"))

# --------------------
# OCR CRNN (load & inference)
# --------------------
OCR_DIR = "ocr_crnn_artifacts"
ocr_model = None
ocr_idx2char = None
OCR_IMG_W, OCR_IMG_H = 220, 60
OCR_BLANK = 0

try:
    import torch
    import torch.nn as nn
except Exception as e:
    torch = None
    nn = None
    app.logger.warning("PyTorch unavailable: OCR endpoints disabled. %s", e)

class CRNN(nn.Module if nn else object):
    def __init__(self, nclass):
        if nn is None:
            raise RuntimeError("PyTorch not available")
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1,64,3,1,1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d((2,2)),
            nn.Conv2d(64,128,3,1,1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d((2,2)),
            nn.Conv2d(128,256,3,1,1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256,256,3,1,1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d((2,1)),
            nn.Conv2d(256,512,3,1,1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512,512,3,1,1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d((2,1)),
            nn.Conv2d(512,512,2,1,0), nn.BatchNorm2d(512), nn.ReLU(),
        )
        self.rnn = nn.LSTM(input_size=1024, hidden_size=256, num_layers=2,
                           bidirectional=True, batch_first=False)
        self.fc = nn.Linear(512, nclass)

    def forward(self, x):
        feats = self.cnn(x)
        B,C,H,W = feats.shape
        t = feats.permute(3,0,1,2).contiguous().view(W, B, C*H)
        y,_ = self.rnn(t)
        y = self.fc(y)
        return y.log_softmax(2)

def ocr_load():
    global ocr_model, ocr_idx2char, OCR_IMG_W, OCR_IMG_H, CHARSET
    cfg_path = os.path.join(OCR_DIR, "charset.json")
    w_path = os.path.join(OCR_DIR, "crnn.pth")
    if not (os.path.isfile(cfg_path) and os.path.isfile(w_path)):
        app.logger.info("[ocr] artifacts not found; skip loading")
        return
    if torch is None:
        app.logger.warning("[ocr] PyTorch not installed; cannot load CRNN")
        return
    try:
        with open(cfg_path, "r") as f:
            cfg = json.load(f)
        charset = cfg["charset"]
        # update global CHARSET for any later use
        CHARSET = charset
        OCR_IMG_W = int(cfg.get("img_w", OCR_IMG_W))
        OCR_IMG_H = int(cfg.get("img_h", OCR_IMG_H))
        nclass = 1 + len(charset)
        model = CRNN(nclass)
        map_loc = "cpu"  # prefer CPU for Flask demo. Change to "cuda" if desired & available.
        state = torch.load(w_path, map_location=map_loc)
        try:
            model.load_state_dict(state, strict=True)
        except Exception as e:
            app.logger.warning("[ocr] strict load failed: %s — trying non-strict load", e)
            model.load_state_dict(state, strict=False)
        model.eval()
        ocr_model = model.to("cpu")
        ocr_idx2char = {i+1: c for i, c in enumerate(charset)}
        globals()["ocr_model"] = ocr_model
        globals()["ocr_idx2char"] = ocr_idx2char
        app.logger.info("[ocr] crnn loaded (cpu)")
    except Exception as e:
        app.logger.exception("[ocr] load error")

ocr_load()

# Tiny LM builder (from training labels if available)
class TinyLM:
    def __init__(self, unigram=None, bigram=None):
        self.unigram = unigram or {}
        self.bigram = bigram or {}
        self.total = sum(self.unigram.values()) if self.unigram else 0
    def score_char(self, ch, prefix_tuple):
        import math
        if not prefix_tuple:
            prior = None
        else:
            last = prefix_tuple[-1]
            prior = ocr_idx2char.get(int(last), None)
        if prior is not None:
            k = (prior, ch)
            if k in self.bigram:
                return math.log(self.bigram[k] + 1e-8)
        if ch in self.unigram and self.total>0:
            return math.log((self.unigram[ch] + 1e-8) / self.total)
        return math.log(1e-8)

def build_lm_from_artifacts():
    # prefer building LM from training labels file if present
    train_lab = os.path.join("data_captcha", "train", "labels.json")
    if os.path.isfile(train_lab):
        try:
            with open(train_lab, "r") as f:
                items = json.load(f)
            unig = {}
            big = {}
            for it in items:
                txt = it["text"]
                for ch in txt:
                    unig[ch] = unig.get(ch, 0) + 1
                for a,b in zip(txt, txt[1:]):
                    big[(a,b)] = big.get((a,b), 0) + 1
            return TinyLM(unigram=unig, bigram=big)
        except Exception as e:
            app.logger.exception("LM build from labels failed")
    # fallback: build tiny uniform LM from charset if available
    cf = os.path.join(OCR_DIR, "charset.json")
    if os.path.isfile(cf):
        try:
            with open(cf, "r") as f:
                cfg = json.load(f)
            chs = cfg.get("charset", "")
            # small unigram with +1 smoothing
            unig = {c: 1 for c in chs}
            return TinyLM(unigram=unig, bigram={})
        except Exception:
            pass
    return None

LM = build_lm_from_artifacts()

# simple greedy collapse decode used in many places
def greedy_decode_torch(logits_tensor):
    # logits_tensor: [T,B,C] torch tensor (log_softmax)
    pred = logits_tensor.argmax(2).cpu().numpy()
    T,B = pred.shape
    texts = []
    for b in range(B):
        seq = pred[:, b]
        prev = -1
        out = []
        for p in seq:
            if p != prev and p != OCR_BLANK:
                out.append(ocr_idx2char.get(int(p), "?"))
            prev = p
        texts.append("".join(out))
    return texts

# Beam search (same basic algorithm used in train_crnn.py)
def collapse_and_remove_blanks(seq):
    out = []
    prev = -1
    for p in seq:
        if p != prev and p != OCR_BLANK:
            out.append(int(p))
        prev = p
    return out

def seq_to_text(seq):
    return "".join(ocr_idx2char.get(int(i), "?") for i in seq)

def beam_search_decode(logits, beam_width=12, lm_weight=0.35):
    # logits: numpy array T x C (log-softmax)
    T, C = logits.shape
    # beams: dict mapping prefix-tuple -> score
    beams = {(): 0.0}
    for t in range(T):
        lp = logits[t]
        next_beams = {}
        topk = np.argsort(lp)[-min(20, C):]
        for prefix, score in beams.items():
            for c in topk:
                s = score + float(lp[c])
                new_pref = prefix + (int(c),)
                # LM contribution
                if LM is not None and c != OCR_BLANK:
                    ch = ocr_idx2char.get(int(c), "")
                    lm_sc = LM.score_char(ch, prefix)
                    s = s + lm_weight * lm_sc
                prev = next_beams.get(new_pref)
                if prev is None or s > prev:
                    next_beams[new_pref] = s
        # prune
        beams = dict(sorted(next_beams.items(), key=lambda kv: kv[1], reverse=True)[:beam_width])
    best_pref = max(beams.items(), key=lambda kv: kv[1])[0]
    collapsed = collapse_and_remove_blanks(best_pref)
    return seq_to_text(collapsed)

# OCR inference route (returns JSON)
@app.post("/ocr_solve")
def ocr_solve():
    if ocr_model is None:
        return jsonify({"ok": False, "error": "ocr-unavailable"}), 400
    f = request.files.get("image")
    if not f:
        return jsonify({"ok": False, "error": "no file"}), 400
    try:
        img = Image.open(io.BytesIO(f.read())).convert("L")
        img = img.resize((OCR_IMG_W, OCR_IMG_H), resample=Image.BILINEAR)
        x = np.array(img).astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        import torch as _torch
        x = _torch.from_numpy(x).unsqueeze(0).unsqueeze(0)  # [B,1,H,W]
        with _torch.no_grad():
            out = ocr_model(x)   # [T,B,C]
            logits_np = out.cpu().numpy()[:,0,:]  # T x C
            # choose beam if LM present
            if LM is not None:
                text = beam_search_decode(logits_np, beam_width=12, lm_weight=0.35)
            else:
                text = greedy_decode_torch(out)[0]
        return jsonify({"ok": True, "text": text})
    except Exception as e:
        app.logger.exception("[ocr] inference error")
        return jsonify({"ok": False, "error": "infer-failed"}), 500

# -------------
# Demo page (interactive captcha)
# -------------
@app.get("/demo_captcha")
def demo_captcha():
    lab_path = os.path.join("data_captcha", "val", "labels.json")
    if not os.path.isfile(lab_path):
        flash("No validation set found (data_captcha/val/labels.json). Generate dataset first.", "error")
        return redirect(url_for("index"))
    with open(lab_path, "r") as f:
        items = json.load(f)
    it = random.choice(items)
    img_path = os.path.join("data_captcha", "val", it["file"])
    try:
        with open(img_path, "rb") as imf:
            b64 = base64.b64encode(imf.read()).decode("ascii")
        img_data = f"data:image/png;base64,{b64}"
    except Exception as e:
        flash("Could not load captcha image: " + str(e), "error")
        return redirect(url_for("index"))
    session["demo_gt"] = it["text"]
    session["demo_img"] = it["file"]
    return render_template("captcha_interactive.html", image_data=img_data, token=session.get("form_token"))

@app.post("/verify_demo")
def verify_demo():
    token = request.form.get("token", "")
    if token and token != session.get("form_token"):
        flash("Session expired. Please reload the demo.", "error")
        return redirect(url_for("demo_captcha"))
    typed = (request.form.get("captcha_answer") or "").strip()
    expected = session.get("demo_gt", "")
    # compute a tiny risk score placeholder (0) since you're not using bot detection now
    score = 0.0
    correct = (typed == expected)
    msg = f"Correct! You typed the expected CAPTCHA ('{expected}')." if correct else f"Incorrect. Expected '{expected}' but you typed '{typed}'."
    return render_template_string("""
      <!doctype html><html><head><meta charset="utf-8"><title>Verify result</title></head><body>
      <h2>CAPTCHA check</h2>
      <p>{{ msg }}</p>
      <p>Bot risk score (disabled in this demo): <strong>{{ score:.3f }}</strong></p>
      <p><a href="{{ url_for('demo_captcha') }}">Try another CAPTCHA</a></p>
      <p><a href="{{ url_for('index') }}">Back to main</a></p>
      </body></html>
    """, msg=msg, score=score)

# TTS for OCR text
@app.get("/ocr_tts")
def ocr_tts():
    txt = (request.args.get("text") or "").strip()
    if not txt:
        return "missing text", 400
    phrase = f"The CAPTCHA result is: {txt}"
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tf:
        path = tf.name
    try:
        engine = pyttsx3.init()
        base_rate = engine.getProperty("rate") or 200
        engine.setProperty("rate", max(130, min(230, base_rate - 10)))
        engine.save_to_file(phrase, path)
        engine.runAndWait()
        return send_file(path, mimetype="audio/wav", as_attachment=False, download_name="ocr_result.wav")
    except Exception as e:
        app.logger.exception("ocr_tts failed")
        return "tts-failed", 500

@app.get("/ocr_info")
def ocr_info():
    info = {
        "ocr_artifacts_exist": os.path.isfile(os.path.join(OCR_DIR, "crnn.pth")) and os.path.isfile(os.path.join(OCR_DIR, "charset.json")),
        "ocr_loaded": ocr_model is not None,
        "ocr_img_w": OCR_IMG_W,
        "ocr_img_h": OCR_IMG_H,
    }
    if 'torch' in globals() and torch is not None:
        info["torch_version"] = getattr(torch, "__version__", "unknown")
        info["cuda_available"] = torch.cuda.is_available()
    return jsonify(info)

@app.get("/ocr_demo")
def ocr_demo():
    return render_template("ocr_demo.html")

# keep simple math submit route
@app.post("/submit")
def submit():
    token = request.form.get("token", "")
    if not token or token != session.get("form_token"):
        flash("Session expired. Please try again.", "error")
        return redirect(url_for("index"))
    if request.form.get("company", "").strip():
        flash("Submission blocked (automated behavior detected).", "error")
        return redirect(url_for("index"))
    issued = session.get("form_issued_at", 0)
    if time.time() - issued < 1.2:
        flash("That was too fast. Please try again.", "error")
        return redirect(url_for("index"))
    expected = session.get("captcha_answer", "")
    user_answer = (request.form.get("captcha_answer") or "").strip()
    if user_answer != expected:
        flash("Incorrect answer. Try again.", "error")
        return redirect(url_for("index"))
    for k in ("captcha_answer", "captcha_text", "form_issued_at", "form_token"):
        session.pop(k, None)
    return render_template("success.html")

if __name__ == "__main__":
    app.run(debug=True)
