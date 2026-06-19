import io
import os
import time
import tempfile
import zipfile
from pathlib import Path
from typing import List, Dict

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")

import torch
import streamlit as st

from configs.config import DEFAULT_CHECKPOINT, CLASS_NAMES, MODEL_INPUT_SIZE, MTCNN_MIN_FACE, MTCNN_CONF_THRESH
from model.model import load_model
from face_utils import load_mtcnn, detect_and_crop_face, scan_video_for_faces, extract_frames_from_video
from inference.gradcam import generate_gradcam
from inference.inference import predict_one_image, compute_video_level_prediction, pil_to_bytes, np_to_pil


st.set_page_config(
    page_title="DeepFake Inspector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Space Mono', monospace; }

.stApp { background: #0d0f14; color: #e8eaf0; }

section[data-testid="stSidebar"] {
    background: #13161e;
    border-right: 1px solid #1e2230;
}
section[data-testid="stSidebar"] .stMarkdown p { color: #9aa3b8; font-size: 0.82rem; }

.card {
    background: #181b26;
    border: 1px solid #232637;
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 16px;
}
.verdict-real  { border-left: 5px solid #22c55e; }
.verdict-fake  { border-left: 5px solid #ef4444; }
.verdict-label { font-family: 'Space Mono', monospace; font-size: 2rem; font-weight: 700; }
.label-real    { color: #22c55e; }
.label-fake    { color: #ef4444; }

.tag {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.74rem;
    font-family: 'Space Mono', monospace;
    margin: 2px;
}
.tag-real { background:#14532d; color:#86efac; }
.tag-fake { background:#450a0a; color:#fca5a5; }
.tag-noface { background:#1c1917; color:#a8a29e; }

.frame-box {
    background: #13161e;
    border: 1px solid #1e2230;
    border-radius: 8px;
    padding: 10px;
    margin-bottom: 8px;
    text-align: center;
}
.frame-meta { font-size: 0.75rem; color: #6b7280; font-family: 'Space Mono', monospace; }
.prob-bar-wrap { height: 8px; background:#1e2230; border-radius:4px; overflow:hidden; margin:4px 0; }
.prob-bar-real { height:100%; background:#22c55e; border-radius:4px; }
.prob-bar-fake { height:100%; background:#ef4444; border-radius:4px; }

hr.divider { border: none; border-top: 1px solid #1e2230; margin: 20px 0; }
</style>
""", unsafe_allow_html=True)


def render_frame_card(fr: Dict, class_names: List[str], idx: int):
    face_found = fr.get("face_found", False)
    frame_pil  = fr.get("frame_pil")
    face_pil   = fr.get("face_pil")
    gcam_arr   = fr.get("gradcam")
    pred       = fr.get("predicted", "—")
    conf       = fr.get("confidence", 0.0)
    ts         = fr.get("timestamp", 0.0)
    fid        = fr.get("frame_id", idx)

    is_fake = pred.lower() == "fake"
    tag_cls = "tag-fake" if is_fake else ("tag-real" if face_found else "tag-noface")
    tag_txt = pred if face_found else "No Face"

    if frame_pil:
        st.image(frame_pil, use_container_width=True)

    st.markdown(
        f'<div class="frame-meta">Frame {fid} | {ts:.2f}s</div>'
        f'<span class="tag {tag_cls}">{tag_txt}</span>',
        unsafe_allow_html=True,
    )

    if not face_found:
        st.caption("⚠️ Không detect được face")
        return

    col_a, col_b = st.columns(2)
    with col_a:
        if face_pil:
            st.image(face_pil, caption="Face crop", use_container_width=True)
    with col_b:
        if gcam_arr is not None:
            st.image(gcam_arr, caption="Grad-CAM", use_container_width=True)

    for cn in class_names:
        prob = fr.get(cn, 0.0)
        bar_cls = "prob-bar-fake" if cn.lower() == "fake" else "prob-bar-real"
        st.markdown(
            f'<div style="font-size:0.75rem;color:#9aa3b8;">{cn}: {prob:.1%}</div>'
            f'<div class="prob-bar-wrap"><div class="{bar_cls}" style="width:{prob*100:.1f}%"></div></div>',
            unsafe_allow_html=True,
        )
    st.caption(f"Conf: {conf:.1%}")


def main():
    st.markdown(
        '<h1 style="font-family:\'Space Mono\',monospace;font-size:1.8rem;margin-bottom:0;">'
        '🔍 DeepFake Video Classification - Nhập môn Thị giác máy tính</h1>'
        '<p style="color:#6b7280;margin-top:4px;font-size:0.9rem;">'
        'FF++ Deepfake Classification · MTCNN + Grad-CAM</p>',
        unsafe_allow_html=True,
    )
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### ⚙️ Cấu hình")

        input_type = st.radio("Loại đầu vào", ["Ảnh", "Video"], horizontal=True)

        accepted = ["jpg", "jpeg", "png", "bmp", "webp"] if input_type == "Ảnh" \
                   else ["mp4", "avi", "mov", "mkv", "webm"]
        uploaded = st.file_uploader(
            f"Upload {input_type}",
            type=accepted,
            help="Tải file lên để bắt đầu phân tích",
        )

        st.markdown("---")
        st.markdown("### Model")

        checkpoint_path = st.text_input("Checkpoint path", value=DEFAULT_CHECKPOINT)
        class_names_raw = st.text_input(
            "Class names (comma-separated)",
            value=", ".join(CLASS_NAMES),
            help="Thứ tự phải khớp với output neuron của model",
        )
        class_names = [c.strip() for c in class_names_raw.split(",") if c.strip()]
        threshold   = st.slider("Ngưỡng quyết định (class 1)", 0.0, 1.0, 0.5, 0.01)

        st.markdown("---")
        st.markdown("### 🎥 Video")

        n_frames     = st.slider("Số frame extract", 4, 60, 16, 2)
        batch_size   = st.slider("Batch size", 1, 16, 4)
        pooling      = st.selectbox("Phương pháp gộp xác suất", ["mean", "max", "topk_mean"])
        topk_k       = st.number_input("Top-K (cho topk_mean)", 2, 30, 5, step=1) \
                       if pooling == "topk_mean" else 5
        keep_largest = st.checkbox("Giữ face lớn nhất / frame", value=True)

        st.markdown("---")
        st.markdown("### MTCNN")
        mtcnn_conf = st.slider("Confidence threshold", 0.50, 0.99, MTCNN_CONF_THRESH, 0.01)

        st.markdown("---")
        run_btn = st.button("▶ Chạy Predict", type="primary", use_container_width=True)

    tab_preview, tab_results, tab_info = st.tabs(["📂 Preview", "📊 Kết quả", "ℹ️ Model Info"])

    with tab_preview:
        if uploaded is None:
            st.info("👆 Upload file để bắt đầu.")
        else:
            if input_type == "Ảnh":
                st.image(uploaded, caption="Ảnh đã upload", use_container_width=True)
            else:
                st.video(uploaded)

    with tab_info:
        device_str = "CUDA ✅" if torch.cuda.is_available() else "CPU"
        st.markdown(f"""
<div class="card">
<b>Model checkpoint:</b> <code>{checkpoint_path}</code><br>
<b>Input size:</b> {MODEL_INPUT_SIZE}×{MODEL_INPUT_SIZE}<br>
<b>Classes:</b> {" · ".join(class_names)}<br>
<b>Device:</b> {device_str}<br>
<b>MTCNN conf threshold:</b> {mtcnn_conf}<br>
<b>Pooling method:</b> {pooling}
</div>
""", unsafe_allow_html=True)

    if not run_btn or uploaded is None:
        return

    with st.spinner("🔄 Đang load model..."):
        try:
            model, target_layer = load_model(checkpoint_path, len(class_names))
        except Exception as e:
            st.error(f"❌ Không load được model: {e}")
            return

    with st.spinner("🔄 Đang load MTCNN..."):
        detector = load_mtcnn(MTCNN_MIN_FACE, mtcnn_conf)
        if detector is None:
            st.error("❌ Không load được MTCNN.")
            return

    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    t_start = time.time()

    if input_type == "Ảnh":
        img_pil = Image.open(tmp_path).convert("RGB")

        with st.spinner("🔍 Detect face..."):
            bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
            face_pil = detect_and_crop_face(bgr, detector, keep_largest)

        if face_pil is None:
            st.error("❌ Không detect được face trong ảnh. Thử ảnh khác hoặc giảm ngưỡng MTCNN.")
            os.unlink(tmp_path)
            return

        with st.spinner("🧠 Inference..."):
            pred = predict_one_image(model, face_pil, class_names)
            pred_idx = class_names.index(pred["predicted"])
            gcam_arr = generate_gradcam(model, target_layer, face_pil, pred_idx)

        elapsed = time.time() - t_start

        with tab_results:
            is_fake = pred["predicted"].lower() == "fake"
            verdict_cls = "verdict-fake" if is_fake else "verdict-real"
            label_cls   = "label-fake"   if is_fake else "label-real"

            st.markdown(f"""
<div class="card {verdict_cls}">
  <div style="color:#9aa3b8;font-size:0.8rem;margin-bottom:4px;">FINAL PREDICTION</div>
  <div class="verdict-label {label_cls}">{pred['predicted'].upper()}</div>
  <div style="color:#9aa3b8;margin-top:4px;">Confidence: {pred['confidence']:.1%} · {elapsed:.2f}s</div>
</div>
""", unsafe_allow_html=True)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(img_pil, caption="Ảnh gốc", use_container_width=True)
            with col2:
                st.image(face_pil, caption="Face crop (MTCNN)", use_container_width=True)
            with col3:
                if gcam_arr is not None:
                    st.image(gcam_arr, caption="Grad-CAM", use_container_width=True)

            st.markdown("#### Xác suất từng class")
            prob_df = pd.DataFrame(
                [[pred[c] for c in class_names]],
                columns=class_names,
            )
            st.dataframe(prob_df.style.format("{:.2%}"), use_container_width=True)

            if gcam_arr is not None:
                gcam_pil   = np_to_pil(gcam_arr)
                gcam_bytes = pil_to_bytes(gcam_pil)
                st.download_button(
                    "⬇ Download Grad-CAM",
                    gcam_bytes,
                    file_name="gradcam.png",
                    mime="image/png",
                )

        os.unlink(tmp_path)
        return

    st.markdown("---")

    with st.spinner("🎞 Đang extract frames..."):
        try:
            raw_frames = extract_frames_from_video(tmp_path, n_frames)
        except Exception as e:
            st.error(f"❌ Không extract được frame: {e}")
            os.unlink(tmp_path)
            return

    if not raw_frames:
        st.error("❌ Video không có frame nào đọc được.")
        os.unlink(tmp_path)
        return

    frame_results: List[Dict] = []
    progress = st.progress(0, text="Đang xử lý frames...")

    face_found_count = 0
    no_face_count    = 0

    for i, (fid, ts, bgr) in enumerate(raw_frames):
        progress.progress((i + 1) / len(raw_frames),
                          text=f"Frame {i+1}/{len(raw_frames)} — {ts:.1f}s")

        rgb_pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        face_pil = detect_and_crop_face(bgr, detector, keep_largest)
        face_found = face_pil is not None

        if not face_found:
            no_face_count += 1

        fr: Dict = {
            "frame_id":   fid,
            "timestamp":  ts,
            "frame_pil":  rgb_pil,
            "face_found": face_found,
            "face_pil":   face_pil,
            "predicted":  "—",
            "confidence": 0.0,
            "gradcam":    None,
        }
        for cn in class_names:
            fr[cn] = 0.0

        if face_found:
            face_found_count += 1
            with torch.no_grad():
                pred = predict_one_image(model, face_pil, class_names)

            if len(class_names) == 2:
                fake_cls = class_names[1]
                if pred[fake_cls] >= threshold:
                    pred["predicted"]  = fake_cls
                    pred["confidence"] = pred[fake_cls]
                else:
                    pred["predicted"]  = class_names[0]
                    pred["confidence"] = pred[class_names[0]]

            fr.update({k: v for k, v in pred.items()})
            pred_idx = class_names.index(fr["predicted"])
            fr["gradcam"] = generate_gradcam(model, target_layer, face_pil, pred_idx)

        frame_results.append(fr)

    progress.empty()

    if face_found_count == 0:
        st.warning("⚠️ Không tìm thấy face trong các frame đã extract. Đang quét toàn bộ video…")
        fallback_face = scan_video_for_faces(tmp_path, detector)
        if fallback_face is None:
            st.error("❌ Không tìm được face nào trong toàn bộ video. Không thể inference.")
            os.unlink(tmp_path)
            return
        else:
            st.info("ℹ️ Tìm được face từ frame khác trong video; dùng để inference đơn lẻ.")
            pred = predict_one_image(model, fallback_face, class_names)
            pred_idx = class_names.index(pred["predicted"])
            gcam_arr = generate_gradcam(model, target_layer, fallback_face, pred_idx)

            with tab_results:
                is_fake = pred["predicted"].lower() == "fake"
                st.markdown(f"""
<div class="card {'verdict-fake' if is_fake else 'verdict-real'}">
  <div class="verdict-label {'label-fake' if is_fake else 'label-real'}">{pred['predicted'].upper()}</div>
  <div style="color:#9aa3b8;">Confidence: {pred['confidence']:.1%} (fallback frame)</div>
</div>""", unsafe_allow_html=True)
                col1, col2, col3 = st.columns(3)
                with col2:
                    st.image(fallback_face, caption="Face crop (fallback)", use_container_width=True)
                with col3:
                    if gcam_arr is not None:
                        st.image(gcam_arr, caption="Grad-CAM", use_container_width=True)
            os.unlink(tmp_path)
            return

    elapsed = time.time() - t_start
    video_pred = compute_video_level_prediction(
        frame_results, class_names, pooling=pooling, topk=int(topk_k)
    )

    with tab_results:
        is_fake     = video_pred.get("predicted", "").lower() == "fake"
        verdict_cls = "verdict-fake" if is_fake else "verdict-real"
        label_cls   = "label-fake"   if is_fake else "label-real"

        st.markdown(f"""
<div class="card {verdict_cls}">
  <div style="color:#9aa3b8;font-size:0.8rem;margin-bottom:4px;">VIDEO FINAL PREDICTION · {pooling.upper()}</div>
  <div class="verdict-label {label_cls}">{video_pred.get('predicted','—').upper()}</div>
  <div style="color:#9aa3b8;margin-top:4px;">
    Confidence: {video_pred.get('confidence', 0):.1%} &nbsp;·&nbsp;
    Frames used: {video_pred.get('n_frames', 0)} &nbsp;·&nbsp;
    Time: {elapsed:.2f}s
  </div>
</div>
""", unsafe_allow_html=True)

        cols_prob = st.columns(len(class_names))
        for ci, cn in enumerate(class_names):
            prob = video_pred.get(cn, 0.0)
            with cols_prob[ci]:
                st.metric(label=cn, value=f"{prob:.1%}")

        st.markdown('<hr class="divider">', unsafe_allow_html=True)

        st.markdown("""
<div class="card">
<b>📋 Session Summary</b><br>
""" + f"""
Frames extracted: <b>{len(frame_results)}</b> &nbsp;·&nbsp;
Faces found: <b>{face_found_count}</b> &nbsp;·&nbsp;
No-face frames: <b>{no_face_count}</b> &nbsp;·&nbsp;
Inference time: <b>{elapsed:.2f}s</b>
</div>
""", unsafe_allow_html=True)

        view_mode = st.radio("View mode", ["Grid", "Detail"], horizontal=True)

        if view_mode == "Grid":
            cols_per_row = st.slider("Cột mỗi hàng", 2, 4, 3)
            for row_start in range(0, len(frame_results), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for ci, fr in enumerate(frame_results[row_start: row_start + cols_per_row]):
                    with row_cols[ci]:
                        with st.container():
                            st.markdown('<div class="frame-box">', unsafe_allow_html=True)
                            render_frame_card(fr, class_names, row_start + ci)
                            st.markdown("</div>", unsafe_allow_html=True)

        else:
            frame_idx = st.slider(
                "Chọn frame",
                0, len(frame_results) - 1, 0,
                format="Frame %d",
            )
            fr = frame_results[frame_idx]
            col_l, col_r = st.columns([1, 1])
            with col_l:
                if fr["frame_pil"]:
                    st.image(fr["frame_pil"], caption=f"Frame {fr['frame_id']} · {fr['timestamp']:.2f}s",
                             use_container_width=True)
            with col_r:
                if fr["face_found"]:
                    if fr["face_pil"]:
                        st.image(fr["face_pil"], caption="Face crop", use_container_width=True)
                    if fr["gradcam"] is not None:
                        st.image(fr["gradcam"], caption="Grad-CAM overlay", use_container_width=True)
                    for cn in class_names:
                        st.metric(label=cn, value=f"{fr.get(cn, 0):.1%}")
                else:
                    st.warning("Không detect được face trong frame này.")

        st.markdown('<hr class="divider">', unsafe_allow_html=True)

        st.markdown("#### 📋 Bảng kết quả chi tiết")
        table_data = []
        for fr in frame_results:
            row = {
                "frame_id":   fr["frame_id"],
                "timestamp":  fr["timestamp"],
                "face_found": "✅" if fr["face_found"] else "❌",
                "predicted":  fr["predicted"],
                "confidence": f"{fr['confidence']:.1%}",
            }
            for cn in class_names:
                row[cn] = f"{fr.get(cn, 0):.3f}"
            table_data.append(row)

        df = pd.DataFrame(table_data)
        st.dataframe(df, use_container_width=True)

        csv_buf = io.StringIO()
        df.to_csv(csv_buf, index=False)
        st.download_button(
            "⬇ Download CSV kết quả",
            csv_buf.getvalue().encode("utf-8"),
            file_name="deepfake_results.csv",
            mime="text/csv",
        )

        gcam_faces = [(fr["frame_id"], fr["gradcam"]) for fr in frame_results
                      if fr.get("gradcam") is not None]
        if gcam_faces:
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w") as zf:
                for fid, garr in gcam_faces:
                    img_bytes = pil_to_bytes(np_to_pil(garr))
                    zf.writestr(f"gradcam_frame_{fid}.png", img_bytes)
            st.download_button(
                "⬇ Download Grad-CAM (ZIP)",
                zip_buf.getvalue(),
                file_name="gradcam_overlays.zip",
                mime="application/zip",
            )

    os.unlink(tmp_path)


if __name__ == "__main__":
    main()