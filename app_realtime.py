import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import time
import threading
from pathlib import Path

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    from ultralytics import YOLO
    DEEP_SORT_AVAILABLE = True
except ImportError as e:
    DEEP_SORT_AVAILABLE = False
    st.error(f"DeepSORT関連パッケージがインストールされていません: {str(e)}")

st.set_page_config(
    page_title="DeepSORT リアルタイムトラッキング",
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

def process_frame(frame, yolo_model, deepsort_tracker, confidence_threshold=0.5):
    """フレームを処理してオブジェクトトラッキング結果を返す"""
    if yolo_model is None or deepsort_tracker is None:
        return frame, []
    
    results = yolo_model(frame)
    
    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())
                
                if conf > confidence_threshold:
                    w = x2 - x1
                    h = y2 - y1
                    detections.append([[x1, y1, w, h], conf, cls])
    
    tracks = deepsort_tracker.update_tracks(detections, frame=frame)
    
    tracked_objects = []
    for track in tracks:
        if not track.is_confirmed():
            continue
        
        track_id = track.track_id
        ltrb = track.to_ltrb()
        
        x1, y1, x2, y2 = map(int, ltrb)
        
        # バウンディングボックスを描画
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
        
        tracked_objects.append({
            'id': track_id,
            'bbox': [x1, y1, x2, y2],
            'center': [(x1 + x2) // 2, (y1 + y2) // 2]
        })
    
    return frame, tracked_objects

def realtime_video_processing(video_path, yolo_model, deepsort_tracker, confidence_threshold, display_placeholder, stats_placeholder, control_state):
    """リアルタイム動画処理"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        st.error("動画ファイルを開けませんでした")
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_time = 1.0 / fps if fps > 0 else 1.0 / 30
    
    frame_count = 0
    start_time = time.time()
    processing_times = []
    
    while control_state['playing']:
        ret, frame = cap.read()
        if not ret:
            if control_state['loop']:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                break
        
        frame_start = time.time()
        
        # フレーム処理
        processed_frame, tracked_objects = process_frame(
            frame.copy(), yolo_model, deepsort_tracker, confidence_threshold
        )
        
        frame_processing_time = time.time() - frame_start
        processing_times.append(frame_processing_time)
        
        # フレームを表示
        display_placeholder.image(
            processed_frame, 
            channels="BGR", 
            caption=f"フレーム {frame_count + 1}/{total_frames}",
            use_column_width=True
        )
        
        # 統計情報を更新
        current_time = time.time()
        elapsed_time = current_time - start_time
        avg_processing_time = np.mean(processing_times[-30:])  # 過去30フレームの平均
        estimated_fps = 1.0 / avg_processing_time if avg_processing_time > 0 else 0
        
        stats_placeholder.metric(
            label="処理統計",
            value=f"{len(tracked_objects)} オブジェクト追跡中",
            delta=f"FPS: {estimated_fps:.1f} | 処理時間: {frame_processing_time*1000:.1f}ms"
        )
        
        frame_count += 1
        
        # フレームレート制御
        sleep_time = max(0, frame_time - frame_processing_time)
        if sleep_time > 0:
            time.sleep(sleep_time)
    
    cap.release()

def main():
    st.title("🎯 DeepSORT リアルタイムオブジェクトトラッキング")
    st.markdown("動画をアップロードしてリアルタイムでオブジェクトトラッキングを実行します")
    
    if not DEEP_SORT_AVAILABLE:
        st.error("必要なパッケージがインストールされていません")
        st.code("uv sync", language="bash")
        st.stop()
    
    # サイドバー設定
    with st.sidebar:
        st.header("⚙️ 設定")
        
        confidence_threshold = st.slider(
            "検出の信頼度閾値", 
            min_value=0.1, 
            max_value=1.0, 
            value=0.5, 
            step=0.1,
            help="この値以上の信頼度を持つ検出のみを表示"
        )
        
        st.subheader("🎮 再生制御")
        loop_video = st.checkbox("ループ再生", value=True)
        
        st.subheader("📊 パフォーマンス情報")
        show_fps = st.checkbox("FPS表示", value=True)
        show_processing_time = st.checkbox("処理時間表示", value=True)
    
    # ファイルアップロード
    uploaded_file = st.file_uploader(
        "📹 動画ファイルを選択してください",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="対応形式: MP4, AVI, MOV, MKV"
    )
    
    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_file_path = tmp_file.name
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("🔴 リアルタイム処理結果")
            display_placeholder = st.empty()
            
        with col2:
            st.subheader("📈 統計情報")
            stats_placeholder = st.empty()
            
            # 制御ボタン
            st.subheader("🎮 制御")
            col_play, col_stop = st.columns(2)
            
            if 'control_state' not in st.session_state:
                st.session_state.control_state = {
                    'playing': False,
                    'loop': loop_video
                }
            
            with col_play:
                if st.button("▶️ 開始", type="primary", use_container_width=True):
                    if not st.session_state.control_state['playing']:
                        with st.spinner("モデルを読み込み中..."):
                            yolo_model, deepsort_tracker = load_models()
                        
                        if yolo_model is not None and deepsort_tracker is not None:
                            st.session_state.control_state['playing'] = True
                            st.session_state.control_state['loop'] = loop_video
                            
                            # バックグラウンドでリアルタイム処理を開始
                            threading.Thread(
                                target=realtime_video_processing,
                                args=(tmp_file_path, yolo_model, deepsort_tracker, confidence_threshold, display_placeholder, stats_placeholder, st.session_state.control_state),
                                daemon=True
                            ).start()
                            
                            st.success("リアルタイム処理を開始しました！")
            
            with col_stop:
                if st.button("⏹️ 停止", use_container_width=True):
                    st.session_state.control_state['playing'] = False
                    st.info("処理を停止しました")
            
            # 動画情報表示
            if st.session_state.control_state['playing'] or st.button("📋 動画情報を表示"):
                cap = cv2.VideoCapture(tmp_file_path)
                if cap.isOpened():
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    duration = frame_count / fps if fps > 0 else 0
                    
                    st.info(f"""
                    **動画情報:**
                    - 解像度: {width}×{height}
                    - FPS: {fps:.1f}
                    - 総フレーム数: {frame_count}
                    - 長さ: {duration:.1f}秒
                    """)
                cap.release()
        
        # 元の動画プレビュー
        with st.expander("📹 元動画プレビュー", expanded=False):
            st.video(uploaded_file)
        
        # 使用方法
        with st.expander("❓ 使用方法", expanded=False):
            st.markdown("""
            ### 🚀 リアルタイム処理の流れ:
            1. **動画アップロード**: 上記でファイルを選択
            2. **設定調整**: サイドバーで信頼度閾値などを調整
            3. **開始ボタン**: ▶️ボタンでリアルタイム処理開始
            4. **リアルタイム表示**: 処理結果がリアルタイムで表示
            5. **停止**: ⏹️ボタンで処理停止
            
            ### 🎯 機能:
            - **リアルタイム物体検出**: YOLOv8による高速検出
            - **多物体追跡**: DeepSORTによる安定した追跡
            - **FPS表示**: リアルタイム処理速度の確認
            - **ループ再生**: 動画の繰り返し再生
            - **動的設定**: 処理中でも閾値の調整可能
            """)
        
        # クリーンアップ
        try:
            os.unlink(tmp_file_path)
        except:
            pass

if __name__ == "__main__":
    main()