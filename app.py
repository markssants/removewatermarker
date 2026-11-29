"""Removedor de marca d'água local.

Rode:  .venv/bin/python app.py   e abra http://localhost:5050
"""
import json
import os
import subprocess
import threading
import uuid

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, render_template, request, send_file

BASE = os.path.dirname(os.path.abspath(__file__))
UPLOADS = os.path.join(BASE, "uploads")
OUTPUTS = os.path.join(BASE, "outputs")
os.makedirs(UPLOADS, exist_ok=True)
os.makedirs(OUTPUTS, exist_ok=True)

import cleaner

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024 * 1024  # 4 GB

videos = {}  # vid -> info
jobs = {}    # job -> status


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_streams", "-show_format", path],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(out)
    v = next(s for s in data["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in data["streams"])
    num, den = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "30/1").split("/")
    fps = float(num) / float(den) if float(den) else 30.0
    if not fps or fps > 240:
        fps = 30.0
    duration = float(data["format"].get("duration") or v.get("duration") or 0)
    color = {k: v.get("color_" + k) for k in ("space", "transfer", "primaries", "range")}
    color["pix_fmt"] = v.get("pix_fmt") or ""
    audio_codec = next((s.get("codec_name") for s in data["streams"] if s["codec_type"] == "audio"), None)
    return fps, duration, has_audio, color, audio_codec


HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}  # HLG (iPhone) e PQ (HDR10)
# nomes do ffprobe -> nomes da matriz no filtro scale
MATRIX = {"bt709": "bt709", "bt2020nc": "bt2020", "bt2020c": "bt2020",
          "smpte170m": "bt601", "bt470bg": "bt601", "smpte240m": "smpte240m", "fcc": "fcc"}


def color_profile(v):
    """Como decodificar e codificar mantendo as cores do original.

    Vídeos de 10 bits ou HDR (iPhone) são processados em RGB de 16 bits e
    exportados em HEVC 10 bits com as mesmas marcações de cor (BT.2020/HLG).
    Com export="compat", saem em H.264 8 bits SDR (BT.709), que toca em qualquer lugar."""
    c = v["color"]
    unknown = (None, "", "unknown", "reserved")
    hdr = c.get("transfer") in HDR_TRANSFERS
    deep = hdr or any(b in c["pix_fmt"] for b in ("10", "12", "16"))
    pre = []  # filtros aplicados logo após decodificar
    if deep and v.get("export") == "compat":
        if hdr or c.get("primaries") == "bt2020" or c.get("space") in ("bt2020nc", "bt2020c"):
            # BT.2020 -> BT.709. O HLG é tratado como curva SDR (é compatível por projeto):
            # as cores ficam certas e só os brilhos muito fortes saturam no branco.
            pre.append("colorspace=all=bt709:ispace=bt2020ncl:iprimaries=bt2020:itrc=bt2020-10"
                       f":irange={'pc' if c.get('range') == 'pc' else 'tv'}:range=tv:format=yuv420p")
            c = {"space": "bt709", "transfer": "bt709", "primaries": "bt709", "range": "tv", "pix_fmt": "yuv420p"}
        else:
            pre.append("format=yuv420p")
            c = dict(c, pix_fmt="yuv420p")
        hdr = deep = False
    matrix = MATRIX.get(c.get("space")) or ("bt709" if v["h"] >= 720 else "bt601")
    rng = "pc" if c.get("range") == "pc" else "tv"
    space = c["space"] if c.get("space") not in unknown else \
        {"bt709": "bt709", "bt601": "smpte170m"}.get(matrix, "bt709")
    # as marcações vão no próprio frame (setparams) e no arquivo (opções -color_*)
    params = {"range": rng, "colorspace": space}
    tags = ["-color_range", rng, "-colorspace", space]
    for opt, key, name in (("-color_primaries", "primaries", "color_primaries"),
                           ("-color_trc", "transfer", "color_trc")):
        if c.get(key) not in unknown:
            tags += [opt, c[key]]
            params[name] = c[key]
    setparams = "setparams=" + ":".join(f"{k}={val}" for k, val in params.items())
    if deep:
        enc = ["-c:v", "libx265", "-crf", "16", "-preset", "medium", "-tag:v", "hvc1",
               "-x265-params", "log-level=error"]
        yuv = "yuv420p10le"
    else:
        enc = ["-c:v", "libx264", "-crf", "18", "-preset", "medium"]
        yuv = "yuv420p"
    return dict(
        hdr=hdr, deep=deep, yuv=yuv, encode=enc + ["-pix_fmt", yuv] + tags,
        rgb="bgr48le" if deep else "bgr24", dtype=np.uint16 if deep else np.uint8,
        # conversão YUV<->RGB explícita, com a mesma matriz nos dois sentidos
        pre=pre,
        to_rgb=",".join(pre + [f"scale=in_color_matrix={matrix}:in_range={rng}"]),
        from_rgb=f"scale=out_color_matrix={matrix}:out_range={rng},format={yuv},{setparams}",
        setparams=setparams,
    )


def audio_args(v):
    if not v["has_audio"]:
        return ["-an"]
    # AAC (o do iPhone) é copiado sem recomprimir
    return ["-c:a", "copy"] if v.get("audio_codec") == "aac" else ["-c:a", "aac", "-b:a", "192k"]


def grab_frame(path, t, dest):
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", path,
         "-frames:v", "1", "-q:v", "2", dest],
        check=True,
    )


@app.route("/")
def index():
    return render_template("index.html")


@app.post("/upload")
def upload():
    f = request.files.get("video")
    if not f:
        abort(400, "nenhum arquivo")
    vid = uuid.uuid4().hex[:12]
    ext = os.path.splitext(f.filename)[1].lower() or ".mp4"
    path = os.path.join(UPLOADS, vid + ext)
    f.save(path)
    try:
        fps, duration, has_audio, color, audio_codec = probe(path)
        frame_path = os.path.join(UPLOADS, vid + "_0.jpg")
        grab_frame(path, 0, frame_path)
        h, w = cv2.imread(frame_path).shape[:2]
    except Exception as e:  # noqa: BLE001
        abort(400, f"não consegui ler o vídeo: {e}")
    videos[vid] = dict(id=vid, path=path, name=f.filename, w=w, h=h, fps=fps,
                       duration=duration, has_audio=has_audio, color=color,
                       audio_codec=audio_codec)
    prof = color_profile(videos[vid])
    return jsonify(id=vid, width=w, height=h, fps=fps, duration=duration,
                   hdr=prof["hdr"], deep=prof["deep"])


@app.get("/frame/<vid>")
def frame(vid):
    v = videos.get(vid) or abort(404)
    t = max(0.0, min(float(request.args.get("t", 0)), max(v["duration"] - 0.05, 0)))
    dest = os.path.join(UPLOADS, f"{vid}_frame.jpg")
    grab_frame(v["path"], t, dest)
    return send_file(dest, mimetype="image/jpeg", max_age=0)


def clamp_box(b, W, H, margin=0):
    x = int(round(b["x"])); y = int(round(b["y"]))
    w = int(round(b["w"])); h = int(round(b["h"]))
    x = max(margin, min(x, W - margin - 2)); y = max(margin, min(y, H - margin - 2))
    w = max(2, min(w, W - margin - x)); h = max(2, min(h, H - margin - y))
    return x, y, w, h


def parse_crop(c, W, H):
    """Enquadramento {x,y,w,h} em pixels do original; None = frame inteiro.
    Valores pares, exigidos pelo H.264 em yuv420p."""
    if not c:
        return None
    try:
        x, y, w, h = (int(float(c[k])) for k in ("x", "y", "w", "h"))
    except (KeyError, TypeError, ValueError):
        abort(400, "enquadramento inválido")
    x = max(0, min(x, W - 16)); y = max(0, min(y, H - 16))
    w = max(16, min(w, W - x)); h = max(16, min(h, H - y))
    x, y, w, h = x - x % 2, y - y % 2, w - w % 2, h - h % 2
    if (x, y, w, h) == (0, 0, W - W % 2, H - H % 2):
        return None
    return x, y, w, h


def box_active(b, t):
    s = b.get("start"); e = b.get("end")
    if s not in (None, "") and t < float(s):
        return False
    if e not in (None, "") and t > float(e):
        return False
    return True


def trim_args(v):
    """Opções de corte do ffmpeg; precisam vir antes do -i."""
    return ["-ss", f"{v['start']:.3f}", "-t", f"{v['duration']:.3f}"]


def run_delogo(job, v, boxes, out):
    filters = []
    for b in boxes:
        x, y, w, h = clamp_box(b, v["w"], v["h"], margin=1)
        f = f"delogo=x={x}:y={y}:w={w}:h={h}"
        s, e = b.get("start"), b.get("end")
        if s not in (None, "") or e not in (None, ""):
            # os tempos das áreas são do vídeo original; após o corte o t começa em 0
            s = float(s or 0) - v["start"]
            e = float(e) - v["start"] if e not in (None, "") else 1e9
            f += f":enable='between(t,{s},{e})'"
        filters.append(f)
    cmd = ["ffmpeg", "-y", "-v", "error", "-progress", "pipe:1",
           *trim_args(v), "-i", v["path"]]
    if v.get("crop"):
        filters.append("crop={2}:{3}:{0}:{1}".format(*v["crop"]))
    prof = color_profile(v)
    filters = prof["pre"] + filters + [f"format={prof['yuv']}", prof["setparams"]]  # fica em YUV o tempo todo: sem conversão de cor
    cmd += ["-vf", ",".join(filters), *prof["encode"], *audio_args(v)]
    cmd += ["-movflags", "+faststart", out]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for line in p.stdout:
        if line.startswith("out_time_us=") and v["duration"]:
            try:
                us = int(line.split("=")[1])
                jobs[job]["progress"] = min(99, us / 1e6 / v["duration"] * 100)
            except ValueError:
                pass
    if p.wait() != 0:
        raise RuntimeError(p.stderr.read()[-800:])


def run_inpaint(job, v, boxes, out, settings):
    W, H, fps = v["w"], v["h"], v["fps"]
    total = max(1, int(v["duration"] * fps))
    # as amostras da máscara automática vêm do vídeo inteiro, não só do trecho cortado
    source = videos[v["id"]]
    prepared = [cleaner.prepare(source, b, clamp_box(b, W, H), settings) for b in boxes]
    prepared = [p for p in prepared if p]
    if boxes and not prepared:
        raise RuntimeError("nenhum logo detectado; aumente a sensibilidade ou use o retângulo inteiro")
    rng = np.random.default_rng(0)
    prof = color_profile(v)

    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", *trim_args(v), "-i", v["path"],
         "-vf", f"{prof['to_rgb']},format={prof['rgb']}",
         "-f", "rawvideo", "-pix_fmt", prof["rgb"], "-"],
        stdout=subprocess.PIPE,
    )
    cx, cy, cw, ch = v.get("crop") or (0, 0, W, H)
    enc_cmd = ["ffmpeg", "-y", "-v", "error",
               "-f", "rawvideo", "-pix_fmt", prof["rgb"], "-s", f"{cw}x{ch}",
               "-r", f"{fps}", "-i", "-"]
    if v["has_audio"]:
        enc_cmd += [*trim_args(v), "-i", v["path"], "-map", "0:v", "-map", "1:a", *audio_args(v)]
    enc_cmd += ["-vf", prof["from_rgb"], *prof["encode"], "-movflags", "+faststart", out]
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    dtype = prof["dtype"]
    size = W * H * 3 * np.dtype(dtype).itemsize
    i = 0
    try:
        while True:
            buf = dec.stdout.read(size)
            if len(buf) < size:
                break
            frame = np.frombuffer(buf, dtype).reshape(H, W, 3).copy()
            t = v["start"] + i / fps
            for p in prepared:
                if box_active(p["box"], t):
                    cleaner.apply(frame, p, settings, rng)
            # a marca é removida no frame inteiro (a IA usa o entorno) e só depois cortamos
            enc.stdin.write(np.ascontiguousarray(frame[cy:cy + ch, cx:cx + cw]).tobytes())
            i += 1
            if i % 10 == 0:
                jobs[job]["progress"] = min(99, i / total * 100)
    finally:
        enc.stdin.close()
        dec.stdout.close()
        dec.wait()
    if enc.wait() != 0:
        raise RuntimeError(enc.stderr.read().decode(errors="ignore")[-800:])


def worker(job, vid, boxes, method, settings, start, end, crop, export):
    # no job, "duration" é a duração do trecho cortado
    v = dict(videos[vid], start=start, duration=end - start, crop=crop, export=export)
    base = os.path.splitext(v["name"])[0]
    out = os.path.join(OUTPUTS, f"{job}.mp4")
    suffix = "_sem_marca" if boxes else "_cortado"
    jobs[job].update(state="running", file=out, download_name=f"{base}{suffix}.mp4")
    try:
        if method in ("inpaint", "lama"):
            run_inpaint(job, v, boxes, out, settings)
        else:
            run_delogo(job, v, grow(boxes, settings), out)
        jobs[job].update(state="done", progress=100)
    except Exception as e:  # noqa: BLE001
        jobs[job].update(state="error", error=str(e))


def grow(boxes, settings):
    """No delogo, o único ajuste é aumentar ou diminuir o retângulo."""
    e = settings["expand"]
    return [dict(b, x=b["x"] - e, y=b["y"] - e, w=b["w"] + 2 * e, h=b["h"] + 2 * e) for b in boxes]


@app.post("/preview")
def preview():
    data = request.get_json(force=True)
    v = videos.get(data.get("id")) or abort(404, "vídeo não encontrado; envie de novo")
    s = cleaner.parse_settings(dict(data.get("settings") or {}, engine="lama" if data.get("method") == "lama" else "cv"))
    t = float(data.get("t") or 0)
    boxes = [b for b in data.get("boxes") or [] if box_active(b, t)]
    frame = cleaner.read_frame(v, t)
    if data.get("method") == "delogo" and boxes and not data.get("showMask"):
        filters = []
        for b in grow(boxes, s):
            x, y, w, h = clamp_box(b, v["w"], v["h"], margin=1)
            filters.append(f"delogo=x={x}:y={y}:w={w}:h={h}")
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{v['w']}x{v['h']}", "-i", "-", "-vf", ",".join(filters),
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
            input=frame.tobytes(), capture_output=True, check=True).stdout
        frame = np.frombuffer(raw, np.uint8).reshape(frame.shape)
    else:
        rng = np.random.default_rng(0)
        for b in boxes:
            if data.get("method") == "delogo":
                b = grow([b], s)[0]
                s = dict(s, mask="rect", expand=0, feather=0)
            p = cleaner.prepare(v, b, clamp_box(b, v["w"], v["h"]), s)
            if not p:
                continue
            if data.get("showMask"):
                region = frame[p["area"]]
                sel = p["core"] > 0
                region[sel] = (region[sel] * .35 + np.array([0, 0, 255]) * .65).astype(np.uint8)
            else:
                cleaner.apply(frame, p, s, rng)
    ok, png = cv2.imencode(".png", frame)
    return Response(png.tobytes(), mimetype="image/png")


@app.post("/process")
def process():
    data = request.get_json(force=True)
    vid = data.get("id")
    if vid not in videos:
        abort(404, "vídeo não encontrado")
    boxes = data.get("boxes") or []
    total = videos[vid]["duration"]
    try:
        start = float(data.get("start") or 0)
        end = float(data.get("end") or total)
    except (TypeError, ValueError):
        abort(400, "tempo de corte inválido")
    start, end = max(0.0, start), min(end, total)
    if end - start < 0.1:
        abort(400, "a saída precisa ser depois da entrada")
    trimmed = start > 0 or end < total
    crop = parse_crop(data.get("crop"), videos[vid]["w"], videos[vid]["h"])
    if not boxes and not trimmed and not crop:
        abort(400, "marque uma área, defina um corte ou um enquadramento")
    method = data.get("method", "delogo")
    settings = cleaner.parse_settings(dict(data.get("settings") or {}, engine="lama" if method == "lama" else "cv"))
    job = uuid.uuid4().hex[:12]
    jobs[job] = dict(state="queued", progress=0)
    threading.Thread(target=worker, args=(job, vid, boxes, method, settings, start, end, crop,
                           "compat" if data.get("export") == "compat" else "keep"),
                     daemon=True).start()
    return jsonify(job=job)


@app.get("/status/<job>")
def status(job):
    j = jobs.get(job) or abort(404)
    return jsonify({k: j.get(k) for k in ("state", "progress", "error")})


@app.get("/result/<job>")
def result(job):
    j = jobs.get(job) or abort(404)
    if j.get("state") != "done":
        abort(409)
    dl = request.args.get("download") == "1"
    return send_file(j["file"], mimetype="video/mp4", as_attachment=dl,
                     download_name=j["download_name"])


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False, threaded=True)
