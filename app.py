import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
from pathlib import Path

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    from ultralytics import YOLO
    DEEP_SORT_AVAILABLE = True
except ImportError as e:
    DEEP_SORT_AVAILABLE = False
    st.error(f"DeepSORT関連パッケージがインストールされていません: {str(e)}")

st.set_page_config(
    page_title="DeepSORT オブジェクトトラッキング",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

def load_models():
    """YOLOとDeepSORTモデルを初期化"""
    if not DEEP_SORT_AVAILABLE:
        return None, None
    
    try:
        yolo_model = YOLO('yolov8n.pt')
        deepsort_tracker = DeepSort(max_age=50)
        return yolo_model, deepsort_tracker
    except Exception as e:
        st.error(f"モデルの読み込みに失敗しました: {str(e)}")
        return None, None

def process_frame(frame, yolo_model, deepsort_tracker):
    """フレームを処理してオブジェクトトラッキング結果を返す"""
    if yolo_model is None or deepsort_tracker is None:
        return frame
    
    results = yolo_model(frame)
    
    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())
                
                if conf > 0.5:
                    w = x2 - x1
                    h = y2 - y1
                    detections.append([[x1, y1, w, h], conf, cls])
    
    tracks = deepsort_tracker.update_tracks(detections, frame=frame)
    
    for track in tracks:
        if not track.is_confirmed():
            continue
        
        track_id = track.track_id
        ltrb = track.to_ltrb()
        
        x1, y1, x2, y2 = map(int, ltrb)
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame, 
            f"ID: {track_id}", 
            (x1, y1 - 10), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.7, 
            (0, 255, 0), 
            2
        )
    
    return frame

def process_video(video_path, yolo_model, deepsort_tracker, progress_bar, status_text):
    """動画を処理してトラッキング結果を返す"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        st.error("動画ファイルを開けませんでした")
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    processed_frames = []
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        processed_frame = process_frame(frame, yolo_model, deepsort_tracker)
        processed_frames.append(processed_frame)
        
        frame_count += 1
        progress = frame_count / total_frames
        progress_bar.progress(progress)
        status_text.text(f"処理中: {frame_count}/{total_frames} フレーム")
    
    cap.release()
    return processed_frames, fps

def main():
    st.title("🎯 DeepSORT オブジェクトトラッキング")
    st.markdown("動画をアップロードしてオブジェクトトラッキングを実行します")
    
    with st.sidebar:
        st.header("設定")
        
        if not DEEP_SORT_AVAILABLE:
            st.error("必要なパッケージがインストールされていません")
            st.code("uv sync", language="bash")
            st.stop()
        
        confidence_threshold = st.slider(
            "検出の信頼度閾値", 
            min_value=0.1, 
            max_value=1.0, 
            value=0.5, 
            step=0.1
        )
    
    uploaded_file = st.file_uploader(
        "動画ファイルを選択してください",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="対応形式: MP4, AVI, MOV, MKV"
    )
    
    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_file_path = tmp_file.name
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("元の動画")
            st.video(uploaded_file)
        
        with col2:
            st.subheader("処理結果")
            
            if st.button("トラッキング開始", type="primary"):
                with st.spinner("モデルを読み込み中..."):
                    yolo_model, deepsort_tracker = load_models()
                
                if yolo_model is not None and deepsort_tracker is not None:
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    processed_frames, fps = process_video(
                        tmp_file_path, 
                        yolo_model, 
                        deepsort_tracker,
                        progress_bar,
                        status_text
                    )
                    
                    if processed_frames:
                        st.success(f"処理完了！ {len(processed_frames)} フレームを処理しました")
                        
                        output_path = "output_tracking.mp4"
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        height, width = processed_frames[0].shape[:2]
                        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                        
                        for frame in processed_frames:
                            out.write(frame)
                        out.release()
                        
                        st.video(output_path)
                        
                        with open(output_path, "rb") as file:
                            st.download_button(
                                label="処理済み動画をダウンロード",
                                data=file.read(),
                                file_name="tracked_video.mp4",
                                mime="video/mp4"
                            )
                else:
                    st.error("モデルの初期化に失敗しました")
        
        os.unlink(tmp_file_path)

if __name__ == "__main__":
    main()