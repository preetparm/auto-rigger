import os, json, subprocess
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_py
from mediapipe.tasks.python import vision
from fastapi import FastAPI, UploadFile, File, Body, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from starlette.requests import Request
import uuid, time, threading, shutil, re

app = FastAPI()
JOBS_DIR = os.environ.get("JOBS_DIR", "/data/jobs")
os.makedirs(JOBS_DIR, exist_ok=True)
SCRIPT = os.path.abspath("auto_rig.py")
INDEX = os.path.abspath("index.html")

pose_det = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=mp_py.BaseOptions(model_asset_path="/models/pose_landmarker_full.task")))
face_det = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=mp_py.BaseOptions(model_asset_path="/models/face_landmarker.task")))


def run_blender(*a):
    """Blender exits with code 0 even when the script crashes, unless --python-exit-code is given."""
    cmd = ["blender", "-b", "--factory-startup", "--python-exit-code", "1",
           "--python", SCRIPT, "--"] + [str(x) for x in a]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=400)
    if r.returncode != 0:
        tail = ((r.stderr or "")[-700:] + "\n" + (r.stdout or "")[-700:]).strip()
        raise RuntimeError(tail)
    return r.stdout


# Proportional template (used when MediaPipe cannot read a cartoon / animal / stylised character)
FALLBACK = {
    "hips": [0.5, 0.50], "spine": [0.5, 0.42], "chest": [0.5, 0.34],
    "neck": [0.5, 0.27], "head": [0.5, 0.215],
    "eye.L": [0.53, 0.19], "eye.R": [0.47, 0.19], "mouth": [0.5, 0.23],
    "shoulder.L": [0.60, 0.30], "elbow.L": [0.72, 0.30], "wrist.L": [0.84, 0.30],
    "shoulder.R": [0.40, 0.30], "elbow.R": [0.28, 0.30], "wrist.R": [0.16, 0.30],
    "hip.L": [0.56, 0.52], "knee.L": [0.56, 0.70], "ankle.L": [0.56, 0.88],
    "hip.R": [0.44, 0.52], "knee.R": [0.44, 0.70], "ankle.R": [0.44, 0.88],
}


def detect_uvs(img_path):
    """MediaPipe 'left' = the character's own left = image RIGHT (bigger x). Names below follow that."""
    mp_img = mp.Image.create_from_file(img_path)
    p_res = pose_det.detect(mp_img)
    f_res = face_det.detect(mp_img)
    uvs = {k: list(v) for k, v in FALLBACK.items()}
    info = {"pose": False, "face": False}
    lm = None

    if p_res.pose_landmarks:
        lm = p_res.pose_landmarks[0]
        sane = (lm[11].y < lm[23].y < lm[27].y and abs(lm[11].x - lm[12].x) > 0.04
                and 0 < lm[0].x < 1 and 0 < lm[0].y < 1)
        if sane:
            info["pose"] = True
            mid = lambda a, b: [(lm[a].x + lm[b].x) / 2, (lm[a].y + lm[b].y) / 2]
            hips, sh, ear, mouth = mid(23, 24), mid(11, 12), mid(7, 8), mid(9, 10)
            torso = max(hips[1] - sh[1], 0.05)
            uvs.update({
                "hips": hips,
                "spine": [(hips[0] + sh[0]) / 2, (hips[1] + sh[1]) / 2],
                "chest": [sh[0], sh[1] + torso * 0.08],
                "neck": [sh[0], sh[1] - torso * 0.04],
                "mouth": mouth,
                "eye.L": [lm[2].x, lm[2].y], "eye.R": [lm[5].x, lm[5].y],
                "shoulder.L": [lm[11].x, lm[11].y], "elbow.L": [lm[13].x, lm[13].y], "wrist.L": [lm[15].x, lm[15].y],
                "shoulder.R": [lm[12].x, lm[12].y], "elbow.R": [lm[14].x, lm[14].y], "wrist.R": [lm[16].x, lm[16].y],
                "hip.L": [lm[23].x, lm[23].y], "knee.L": [lm[25].x, lm[25].y], "ankle.L": [lm[27].x, lm[27].y],
                "hip.R": [lm[24].x, lm[24].y], "knee.R": [lm[26].x, lm[26].y], "ankle.R": [lm[28].x, lm[28].y],
            })

    if f_res.face_landmarks:
        f = f_res.face_landmarks[0]
        avg = lambda *ids: [sum(f[i].x for i in ids) / len(ids), sum(f[i].y for i in ids) / len(ids)]
        if len(f) >= 478:           # iris centres: 473 = character's left, 468 = character's right
            eL, eR = avg(473), avg(468)
        else:                       # eye corners
            eL, eR = avg(263, 362), avg(33, 133)
        dist = abs(eL[0] - eR[0])
        ok = eL[0] > eR[0] and dist > 0.01
        if ok and info["pose"]:
            ok = dist < abs(lm[11].x - lm[12].x) * 0.7 and eL[1] < (lm[11].y + lm[12].y) / 2
        if ok:
            info["face"] = True
            uvs["eye.L"], uvs["eye.R"], uvs["mouth"] = eL, eR, avg(13, 14)
    # head pivot = top of the neck (below the chin), found between the mouth and the neck base.
    # (Putting it at eye level makes the neck bone stretch across the whole face.)
    m, n = uvs["mouth"], uvs["neck"]
    uvs["head"] = [m[0] + (n[0] - m[0]) * 0.55, m[1] + (n[1] - m[1]) * 0.55]
    return uvs, info


def sample_skin(img_path, uvs):
    """Average colour of the cheek area (below each eye, towards the mouth) -> hex for eyelids/lashes."""
    img = cv2.imread(img_path)
    if img is None:
        return None
    h, w = img.shape[:2]
    vals = []
    mu, mv = uvs["mouth"]
    for s in ("eye.L", "eye.R"):
        eu, ev = uvs[s]
        x, y = int(eu * w), int((ev + (mv - ev) * 0.7) * h)
        if 4 <= x < w - 4 and 4 <= y < h - 4:
            patch = img[y - 3:y + 4, x - 3:x + 4].reshape(-1, 3)
            vals.append(np.median(patch, axis=0))
    if not vals:
        return None
    b, g, r = np.mean(vals, axis=0)
    if min(r, g, b) > 245:      # sampled the white background
        return None
    return "#%02x%02x%02x" % (int(r), int(g), int(b))



MAX_UPLOAD = int(os.environ.get("MAX_UPLOAD_MB", "80")) * 1024 * 1024
MAX_PARALLEL = int(os.environ.get("MAX_PARALLEL", "1"))
JOB_TTL = int(os.environ.get("JOB_TTL_MIN", "60")) * 60
PER_IP_PER_HOUR = int(os.environ.get("PER_IP_PER_HOUR", "20"))

sem = threading.BoundedSemaphore(MAX_PARALLEL)       # how many Blender runs at once
detect_lock = threading.Lock()                       # MediaPipe objects are not thread-safe
state_lock = threading.Lock()
jobs = {}                                            # job id -> {"analysis": {...}, "rig": {...}}
hits = {}                                            # ip -> [timestamps]


def job_dir(job):
    if not re.fullmatch(r"[0-9a-f]{32}", job or ""):
        raise HTTPException(404, "Unknown job")
    return os.path.join(JOBS_DIR, job)


def client_ip(request):
    return request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")


def rate_limit(request):
    ip, now = client_ip(request), time.time()
    with state_lock:
        recent = [t for t in hits.get(ip, []) if now - t < 3600]
        if len(recent) >= PER_IP_PER_HOUR:
            raise HTTPException(429, "Too many uploads. Try again later.")
        recent.append(now)
        hits[ip] = recent


def cleanup():
    now = time.time()
    for name in os.listdir(JOBS_DIR):
        p = os.path.join(JOBS_DIR, name)
        try:
            if now - os.path.getmtime(p) > JOB_TTL:
                shutil.rmtree(p, ignore_errors=True)
                jobs.pop(name, None)
        except OSError:
            pass


def set_state(job, kind, **kw):
    with state_lock:
        jobs.setdefault(job, {}).setdefault(kind, {}).update(kw)


def analyze(job):
    d = job_dir(job)
    try:
        set_state(job, "analysis", state="queued")
        with sem:
            set_state(job, "analysis", state="running")
            mesh_p, img_p, cam_p = f"{d}/input.glb", f"{d}/front.png", f"{d}/cam.json"
            uv_p, pins_p = f"{d}/uv.json", f"{d}/pins.json"
            run_blender("--mode", "render", "--mesh", mesh_p, "--img", img_p, "--cam", cam_p)
            with detect_lock:
                uvs, info = detect_uvs(img_p)
            skin = sample_skin(img_p, uvs)
            with open(uv_p, "w") as f:
                json.dump(uvs, f)
            run_blender("--mode", "project", "--mesh", mesh_p, "--cam", cam_p, "--uv", uv_p, "--pins", pins_p)
        with open(cam_p) as f:
            inspection = json.load(f).get("inspection", {})
        with open(pins_p) as f:
            pins = json.load(f)
        set_state(job, "analysis", state="done", result={"pins": pins, "inspection": inspection, "skin": skin, "detect": info})
    except Exception as e:
        set_state(job, "analysis", state="error", error=str(e)[-800:])


def do_rig(job, payload):
    d = job_dir(job)
    try:
        set_state(job, "rig", state="queued", error=None)
        with sem:
            set_state(job, "rig", state="running")
            out_p = f"{d}/rigged.glb"
            if os.path.exists(out_p):
                os.remove(out_p)
            with open(f"{d}/pins_final.json", "w") as f:
                json.dump(payload, f)
            run_blender("--mode", "rig", "--mesh", f"{d}/input.glb", "--pins", f"{d}/pins_final.json", "--out", out_p)
            if not os.path.exists(out_p):
                raise RuntimeError("Blender finished but no rigged.glb was written.")
        set_state(job, "rig", state="done")
    except Exception as e:
        set_state(job, "rig", state="error", error=str(e)[-800:])


@app.post("/api/upload")
async def upload_glb(request: Request, file: UploadFile = File(...)):
    rate_limit(request)
    cleanup()
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"File too large (max {MAX_UPLOAD // 1048576} MB).")
    if data[:4] != b"glTF":
        raise HTTPException(400, "Please upload a binary .glb file.")
    job = uuid.uuid4().hex
    d = job_dir(job)
    os.makedirs(d)
    with open(f"{d}/input.glb", "wb") as f:
        f.write(data)
    threading.Thread(target=analyze, args=(job,), daemon=True).start()
    return {"job": job}


@app.get("/api/analysis/{job}")
def analysis_status(job: str):
    job_dir(job)
    return jobs.get(job, {}).get("analysis", {"state": "queued"})


@app.get("/api/model/{job}")
def get_model(job: str):
    return FileResponse(f"{job_dir(job)}/input.glb")


@app.post("/api/rig/{job}")
def start_rig(job: str, payload: dict = Body(...)):
    d = job_dir(job)
    if not os.path.exists(f"{d}/input.glb"):
        raise HTTPException(404, "Job expired. Please upload the model again.")
    set_state(job, "rig", state="queued", error=None)   # reset so the browser never sees an old "done"
    threading.Thread(target=do_rig, args=(job, payload), daemon=True).start()
    return {"ok": True}


@app.get("/api/rig/{job}")
def rig_status(job: str):
    job_dir(job)
    return jobs.get(job, {}).get("rig", {"state": "queued"})


@app.get("/api/download/{job}")
def download_rig(job: str):
    p = f"{job_dir(job)}/rigged.glb"
    if not os.path.exists(p):
        raise HTTPException(404, "Not rigged yet.")
    return FileResponse(p, filename="rigged_character.glb")


MAX_ANIM_FRAMES = int(os.environ.get("MAX_ANIM_FRAMES", "1800"))


def do_anim(job, payload):
    d = job_dir(job)
    try:
        set_state(job, "anim", state="queued", error=None)
        with sem:
            set_state(job, "anim", state="running")
            fmt = "glb" if payload.get("format") == "glb" else "fbx"
            out_p = f"{d}/animation.{fmt}"
            if os.path.exists(out_p):
                os.remove(out_p)
            with open(f"{d}/anim.json", "w") as f:
                json.dump(payload, f)
            run_blender("--mode", "anim", "--mesh", f"{d}/rigged.glb", "--anim", f"{d}/anim.json",
                        "--out", out_p, "--fmt", fmt)
            if not os.path.exists(out_p):
                raise RuntimeError(f"Blender finished but no animation.{fmt} was written.")
        set_state(job, "anim", state="done", fmt=fmt)
    except Exception as e:
        set_state(job, "anim", state="error", error=str(e)[-800:])


@app.post("/api/anim/{job}")
def start_anim(job: str, payload: dict = Body(...)):
    d = job_dir(job)
    if not os.path.exists(f"{d}/rigged.glb"):
        raise HTTPException(404, "Rig the model first (or the job expired).")
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        raise HTTPException(400, "No animation frames.")
    if len(frames) > MAX_ANIM_FRAMES:
        raise HTTPException(413, f"Too many frames (max {MAX_ANIM_FRAMES}). Lower the FPS or the length.")
    set_state(job, "anim", state="queued", error=None)   # reset so the browser never sees an old "done"
    threading.Thread(target=do_anim, args=(job, payload), daemon=True).start()
    return {"ok": True}


@app.get("/api/anim/{job}")
def anim_status(job: str):
    job_dir(job)
    return jobs.get(job, {}).get("anim", {"state": "queued"})


@app.get("/api/download-anim/{job}")
def download_anim(job: str, fmt: str = "fbx"):
    fmt = "glb" if fmt == "glb" else "fbx"
    p = f"{job_dir(job)}/animation.{fmt}"
    if not os.path.exists(p):
        raise HTTPException(404, "No animation exported yet.")
    return FileResponse(p, filename=f"animated_character.{fmt}")


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def index():
    with open(INDEX, encoding="utf-8") as f:
        return f.read()
