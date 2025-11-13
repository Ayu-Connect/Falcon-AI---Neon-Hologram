# FINAL: Falcon - Neon Glass Hologram Streamlit App (Option A)
# Save as app.py inside your project folder and run: streamlit run app.py

import streamlit as st
import streamlit.components.v1 as components
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
import tempfile
import time
import os
import base64
from datetime import datetime

# ----------------------------- CONFIG -----------------------------
st.set_page_config(page_title="Falcon AI Vision — Neon Hologram", layout="wide", page_icon="🦅")
ROOT = os.path.abspath(os.path.dirname(__file__))

# default model paths to try (adjust if your best.pt is elsewhere)
MODEL_CANDIDATES = [
    os.path.join(ROOT, "runs", "detect", "train2", "weights", "best.pt"),
    os.path.join(ROOT, "runs", "train", "exp", "weights", "best.pt"),
    os.path.join(ROOT, "runs", "train", "best.pt"),
    os.path.join(ROOT, "best.pt"),
    os.path.join(ROOT, "yolov8s.pt"),
]

def find_model():
    for p in MODEL_CANDIDATES:
        if os.path.exists(p):
            return p
    return None

MODEL_PATH = find_model()

# ----------------------------- STYLES (Neon Glass) -----------------------------
NEON_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&display=swap');

:root{
  --neon1: #00eaff;
  --neon2: #0078ff;
  --glass: rgba(255,255,255,0.04);
}

body {
  background: radial-gradient(circle at 20% 10%, #071026 0%, #02030b 40%, #000000 100%);
  color: #dfefff;
  font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}

h1, h2, h3 { font-family: 'Orbitron', sans-serif; color: #e8fbff; text-shadow: 0 0 16px rgba(0,230,255,0.08); }

.card {
  background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
  border-radius: 16px;
  padding: 18px;
  border: 1px solid rgba(0,230,255,0.08);
  box-shadow: 0 8px 40px rgba(0,60,120,0.18), inset 0 0 30px rgba(0,120,255,0.02);
  backdrop-filter: blur(12px);
}

.upload-card { padding: 16px; border-radius: 14px; }

.btn-neon {
  background: linear-gradient(90deg, var(--neon1), var(--neon2));
  color: white;
  border-radius: 12px;
  padding: 10px 18px;
  font-weight: 600;
  box-shadow: 0 6px 24px rgba(0,120,255,0.12);
  border: none;
}

.small-muted { color: #9fb7d9; font-size: 0.9rem; opacity:0.9; }

.footer-note { text-align:center; color:#9fb7d9; margin-top:18px; opacity:0.7; }

/* hologram card */
#holo-wrap{ perspective:1000px; display:flex; justify-content:center; }
#holo-card{
  width:170px; height:170px; border-radius:16px; position:relative;
  transform-style:preserve-3d; animation: rotateY 7s linear infinite;
  border:1px solid rgba(0,255,255,0.10);
  box-shadow: 0 16px 60px rgba(0,200,255,0.06);
  background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(10,16,25,0.04));
}
#holo-card img{ width:120px; margin:20px auto; display:block; filter: drop-shadow(0 8px 30px rgba(0,200,255,0.08)); }
#holo-glow{ position:absolute; left:-30px; top:-40px; width:240px; height:240px; filter:blur(16px); mix-blend-mode:screen; pointer-events:none;
  background: radial-gradient(circle at 30% 20%, rgba(0,230,255,0.18), transparent 25%), radial-gradient(circle at 70% 80%, rgba(0,120,255,0.12), transparent 30%);
}

@keyframes rotateY {
  0% { transform: rotateY(0deg) translateZ(0px); }
  50% { transform: rotateY(180deg) translateZ(8px) rotateX(3deg); }
  100% { transform: rotateY(360deg) translateZ(0px); }
}
.holo-pulse { animation: pulseGlow 0.9s ease-in-out 1; }
@keyframes pulseGlow {
  0% { box-shadow: 0 0 0 0 rgba(0,230,255,0.12); transform: scale(1); }
  50% { box-shadow: 0 0 60px 18px rgba(0,230,255,0.14); transform: scale(1.03); }
  100% { box-shadow: 0 0 0 0 rgba(0,230,255,0.00); transform: scale(1); }
}

/* small helpers */
.stat-box { border-radius:12px; padding:10px; background: rgba(255,255,255,0.02); border:1px solid rgba(0,200,255,0.04); }
</style>
"""
st.markdown(NEON_CSS, unsafe_allow_html=True)

# ----------------------------- HEADER -----------------------------
st.markdown("<h1 style='text-align:center;'>🦅 Falcon AI — Neon Hologram Vision</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;' class='small-muted'>Futuristic object detection demo — upload image or use live camera. Model trained on Falcon synthetic data.</p>", unsafe_allow_html=True)

# ----------------------------- MODEL LOAD -----------------------------
if MODEL_PATH:
    try:
        model = YOLO(MODEL_PATH)  # load model (will use CPU by default if GPU unavailable)
        st.success(f"Model loaded: {os.path.basename(MODEL_PATH)}")
    except Exception as e:
        st.error("Error loading model file. Check MODEL_PATH. " + str(e))
        model = None
else:
    st.error("No model found. Place your `best.pt` in runs/... or set MODEL_PATH.")
    model = None

# ----------------------------- SIDEBAR CONTROLS -----------------------------
st.sidebar.title("⚙ Controls")
enable_holo = st.sidebar.checkbox("Enable Hologram", value=True)
enable_sound = st.sidebar.checkbox("Enable Sound", value=True)
camera_fps = st.sidebar.slider("Camera throttle (sec per inference)", 0.2, 2.0, 0.6, 0.1)
save_outputs = st.sidebar.checkbox("Auto-save results", value=True)
st.sidebar.markdown("---")
st.sidebar.markdown("Model path:")
st.sidebar.text(os.path.relpath(MODEL_PATH) if MODEL_PATH else "Not found")

# model switcher (if user has multiple models)
st.sidebar.markdown("---")
st.sidebar.markdown("**Model switcher (optional)**")
available_models = [p for p in MODEL_CANDIDATES if os.path.exists(p)]
sel_model = st.sidebar.selectbox("Choose model", options=available_models or ["None"], index=0 if available_models else 0)
if sel_model and os.path.exists(sel_model) and sel_model != MODEL_PATH:
    # lazy reload on selection - keep simple: warn user to restart app after changing
    st.sidebar.markdown("⚠ Restart app to apply model change", unsafe_allow_html=True)

# ----------------------------- HOLOGRAM + SOUND HTML BLOCK -----------------------------
HOLO_HTML = """
<div id="holo-wrap">
  <div id="holo-card">
    <img id="holo-logo" src="{logo_src}" alt="Falcon">
    <div id="holo-glow"></div>
  </div>
</div>
<style>
/* small override so streamlit container doesn't crop */
#holo-wrap { margin: 6px auto 12px; }
</style>
<script>
window.__falcon_audio = window.__falcon_audio || (function(){
  const actx = new (window.AudioContext || window.webkitAudioContext)();
  return {
    beep: function(freq=880, dur=0.12, vol=0.12){
      try {
        const o = actx.createOscillator();
        const g = actx.createGain();
        o.type = 'sine'; o.frequency.value = freq; g.gain.value = vol;
        o.connect(g); g.connect(actx.destination);
        o.start();
        setTimeout(()=>{ o.stop(); }, dur*1000);
      } catch(e){ console.warn(e); }
    },
    chime: function(){ this.beep(880,0.05,0.08); setTimeout(()=>this.beep(1320,0.08,0.12),80); }
  };
})();
function play_scan(){ window.__falcon_audio.beep(620,0.06,0.06); window.__falcon_audio.beep(740,0.04,0.06); }
function play_success(){ window.__falcon_audio.chime(); }
function pulseHolo(){ const card=document.getElementById('holo-card'); if(card){ card.classList.remove('holo-pulse'); void card.offsetWidth; card.classList.add('holo-pulse'); } }
</script>
"""

def show_hologram(logo_path=None):
    if not enable_holo:
        return
    if logo_path and os.path.exists(logo_path):
        logo_src = logo_path
    else:
        svg = "<svg xmlns='http://www.w3.org/2000/svg' width='200' height='200'><rect rx='30' width='100%' height='100%' fill='#021' /><text x='50%' y='54%' font-size='28' fill='#0ff' text-anchor='middle'>FALCON</text></svg>"
        logo_src = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()

    safe_html = HOLO_HTML.replace("{logo_src}", logo_src)
    components.html(safe_html, height=260)



# ----------------------------- SESSION HISTORY -----------------------------
if "history" not in st.session_state:
    st.session_state.history = []

def add_history_item(path):
    st.session_state.history.insert(0, {"path": path, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
    # keep last 40
    if len(st.session_state.history) > 40:
        st.session_state.history.pop()

# ----------------------------- UTILS -----------------------------
def run_yolo_on_image(img_np):
    """Accepts OpenCV image (BGR or RGB np array), returns annotated RGB array and result object."""
    if model is None:
        raise RuntimeError("Model not loaded")
    # ultralytics model accepts path, PIL, or numpy (BGR) - ensure correct type
    # model(..., device='cpu') uses CPU explicitly
    results = model(img_np, imgsz=640, device="cpu")
    annotated = results[0].plot()  # returns RGB array
    return annotated, results[0]

def save_image_from_array(arr, folder="runs", prefix="predict"):
    os.makedirs(folder, exist_ok=True)
    fname = datetime.now().strftime(f"{prefix}_%Y%m%d_%H%M%S.jpg")
    path = os.path.join(folder, fname)
    Image.fromarray(arr).save(path)
    return path

# ----------------------------- LAYOUT -----------------------------
col_left, col_right = st.columns([1, 1.4])

with col_left:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    show_hologram(os.path.join(ROOT, "assets", "logo.png"))
    st.markdown("<h3 style='margin-top:6px;'>🚀 Quick Controls</h3>", unsafe_allow_html=True)
    st.write("Upload an image for detection, or open the live camera.")
    st.markdown("<div class='small-muted'>Model inference runs on CPU (throttled for webcam). Toggle hologram & sound from sidebar.</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col_right:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h3>🛰️ Performance Stats</h3>", unsafe_allow_html=True)
    # placeholder stats (will be updated live)
    stats_col1, stats_col2, stats_col3 = st.columns(3)
    stats_col1.markdown("<div class='stat-box'><b>Model</b><br><small>{}</small></div>".format(os.path.basename(MODEL_PATH) if MODEL_PATH else "N/A"), unsafe_allow_html=True)
    stats_col2.markdown("<div class='stat-box'><b>Mode</b><br><small>CPU Inference</small></div>", unsafe_allow_html=True)
    stats_col3.markdown("<div class='stat-box'><b>Saved outputs</b><br><small>{}</small></div>".format(len(st.session_state.history)), unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>")

tabs = st.tabs(["📤 Upload Image", "📷 Live Camera", "📁 History & Outputs"])

# ----------------------------- TAB: Upload Image -----------------------------
with tabs[0]:
    st.markdown("<div class='card upload-card'>", unsafe_allow_html=True)
    st.subheader("Upload Image for Falcon Detection")
    uploaded = st.file_uploader("Choose image (jpg/png)", type=["jpg", "jpeg", "png"])
    confidence = st.slider("Detection confidence threshold", 0.1, 0.9, 0.25, 0.05)
    run_button = st.button("Run Detection", key="upload_run", help="Run model on uploaded image")
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded:
        # read into numpy BGR for opencv usage
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption="Uploaded (preview)", use_column_width=True)

        if run_button:
            with st.spinner("Running Falcon inference..."):
                try:
                    annotated, res = run_yolo_on_image(img_bgr)
                    # show result
                    st.image(annotated, caption="Detection Result", use_column_width=True)
                    # save
                    if save_outputs:
                        out_path = save_image_from_array(annotated, folder=os.path.join(ROOT, "runs", "predict"), prefix="upload")
                        add_history_item(out_path)
                        st.success(f"Saved: {out_path}")
                    # list detected classes (counts)
                    labels = [int(b.cls[0]) for b in res.boxes] if len(res.boxes) else []
                    if labels:
                        names = res.names
                        counts = {}
                        for idx in labels:
                            nm = names[idx]
                            counts[nm] = counts.get(nm, 0) + 1
                        st.markdown("**Detected:**")
                        for k, v in counts.items():
                            st.write(f"- {k}: **{v}**")
                    else:
                        st.info("No objects detected.")
                    # trigger sound/holo
                    if enable_sound:
                        components.html("<script>play_scan(); setTimeout(play_success,140);</script>", height=0)
                    if enable_holo:
                        components.html("<script>pulseHolo();</script>", height=0)
                except Exception as e:
                    st.error("Inference error: " + str(e))

# ----------------------------- TAB: Live Camera -----------------------------
with tabs[1]:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Live Camera Detection (throttled)")
    colA, colB = st.columns([1,2])
    with colA:
        if "cam_running" not in st.session_state:
            st.session_state.cam_running = False
        start = st.button("Start Camera", key="start_cam")
        stop = st.button("Stop Camera", key="stop_cam")
        st.write("Throttle (sec / inference):", camera_fps)
    with colB:
        frame_placeholder = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

    if start:
        st.session_state.cam_running = True

    if stop:
        st.session_state.cam_running = False

    if st.session_state.cam_running:
        cap = cv2.VideoCapture(0)
        last = 0
        fps_display = st.empty()
        try:
            while st.session_state.cam_running:
                ret, frame = cap.read()
                if not ret:
                    st.warning("Camera read failed.")
                    break
                now = time.time()
                # display raw frame while waiting for next inference
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)

                if now - last >= camera_fps:
                    # run inference
                    annotated, res = run_yolo_on_image(frame)
                    annotated_rgb = annotated  # results[0].plot returns RGB
                    frame_placeholder.image(annotated_rgb, channels="RGB", use_column_width=True)
                    last = now
                    # show sound/holo
                    if enable_sound:
                        components.html("<script>play_scan();</script>", height=0)
                    if enable_holo:
                        components.html("<script>pulseHolo();</script>", height=0)
                    # optionally save snapshot
                    if save_outputs:
                        snapshot = save_image_from_array(annotated_rgb, folder=os.path.join(ROOT, "runs", "predict"), prefix="cam")
                        add_history_item(snapshot)
                        # update stats quickly
                        fps_display.markdown(f"Saved snapshot: {os.path.basename(snapshot)}")
                # small sleep so UI stays responsive
                time.sleep(0.01)
        except Exception as e:
            st.error("Camera loop error: " + str(e))
        finally:
            try:
                cap.release()
            except:
                pass
            st.session_state.cam_running = False
            st.success("Camera stopped.")

# ----------------------------- TAB: History & Outputs -----------------------------
with tabs[2]:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Detection History & Saved Outputs")
    if len(st.session_state.history) == 0:
        st.info("No saved results yet. Run detection to create saved snapshots.")
    else:
        for item in st.session_state.history:
            cols = st.columns([1, 5])
            with cols[0]:
                if os.path.exists(item["path"]):
                    st.image(item["path"], width=160)
                else:
                    st.text("Missing")
            with cols[1]:
                st.markdown(f"**{os.path.basename(item['path'])}**")
                st.markdown(f"*{item['time']}*")
                if os.path.exists(item["path"]):
                    dl = st.download_button("Download", data=open(item["path"], "rb"), file_name=os.path.basename(item["path"]))
                    if st.button("Remove", key=item["path"]):
                        try:
                            os.remove(item["path"])
                            # remove from history
                            st.session_state.history = [h for h in st.session_state.history if h["path"] != item["path"]]
                            st.success("Removed file and history entry.")
                            st.experimental_rerun()
                        except Exception as e:
                            st.error("Remove failed: " + str(e))
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div class='footer-note'>Falcon AI — built with synthetic Falcon data • Use-Case: Space Station Safety Detection</div>", unsafe_allow_html=True)
