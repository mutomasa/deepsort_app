import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import time
import threading
from pathlib import Path
import queue

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    from ultralytics import YOLO
    DEEP_SORT_AVAILABLE = True
except ImportError as e:
    DEEP_SORT_AVAILABLE = False
    st.error(f"DeepSORT関連パッケージがインストールされていません: {str(e)}")

st.set_page_config(
    page_title="DeepSORT ライブトラッキング",
    page_icon="📹",
    layout="wide",
    initial_sidebar_state="expanded"
)

class VideoProcessor:
    def __init__(self):
        self.yolo_model = None
        self.deepsort_tracker = None
        self.processing_queue = queue.Queue(maxsize=5)
        self.result_queue = queue.Queue(maxsize=5)
        self.is_processing = False
        
    def load_models(self):
        """モデルを読み込み"""
        if not DEEP_SORT_AVAILABLE:
            return False
        try:
            self.yolo_model = YOLO('yolov8n.pt')
            self.deepsort_tracker = DeepSort(max_age=50)
            return True
        except Exception as e:
            st.error(f"モデルの読み込みに失敗しました: {str(e)}")
            return False
    
    def process_frame(self, frame, confidence_threshold=0.5):
        """フレーム処理"""
        if self.yolo_model is None or self.deepsort_tracker is None:
            return frame, [], {}
        
        results = self.yolo_model(frame)
        
        detections = []
        detection_info = []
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
                        detection_info.append({
                            'class': cls,
                            'confidence': conf,
                            'bbox': [x1, y1, x2, y2]
                        })
        
        tracks = self.deepsort_tracker.update_tracks(detections, frame=frame)
        
        tracked_objects = []
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
        
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            ltrb = track.to_ltrb()
            
            x1, y1, x2, y2 = map(int, ltrb)
            # track_idを整数に変換してからmodulo演算
            color_index = hash(str(track_id)) % len(colors)
            color = colors[color_index]
            
            # バウンディングボックス描画
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            
            # ID表示
            cv2.putText(
                frame, 
                f"ID: {track_id}", 
                (x1, y1 - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, 
                color, 
                2
            )
            
            # 中心点描画
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            cv2.circle(frame, center, 5, color, -1)
            
            tracked_objects.append({
                'id': track_id,
                'bbox': [x1, y1, x2, y2],
                'center': center,
                'color': color
            })
        
        stats = {
            'total_detections': len(detection_info),
            'total_tracks': len(tracked_objects),
            'detection_info': detection_info
        }
        
        return frame, tracked_objects, stats

def webcam_capture(processor, confidence_threshold, display_placeholder, stats_placeholder, control_state):
    """ウェブカメラからのリアルタイム処理"""
    cap = cv2.VideoCapture(0)  # デフォルトカメラ
    
    if not cap.isOpened():
        st.error("ウェブカメラが見つかりません")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    frame_count = 0
    start_time = time.time()
    processing_times = []
    
    while control_state['recording']:
        ret, frame = cap.read()
        if not ret:
            continue
        
        frame_start = time.time()
        
        # フレーム処理
        processed_frame, tracked_objects, stats = processor.process_frame(
            frame.copy(), confidence_threshold
        )
        
        frame_processing_time = time.time() - frame_start
        processing_times.append(frame_processing_time)
        
        # フレームを表示
        display_placeholder.image(
            processed_frame, 
            channels="BGR", 
            caption=f"ライブフィード - フレーム {frame_count + 1}",
            use_column_width=True
        )
        
        # 統計情報更新
        if len(processing_times) > 0:
            avg_processing_time = np.mean(processing_times[-30:])
            estimated_fps = 1.0 / avg_processing_time if avg_processing_time > 0 else 0
            
            stats_info = f"""
            **📊 リアルタイム統計:**
            - 追跡中: {stats['total_tracks']} オブジェクト
            - 検出数: {stats['total_detections']}
            - FPS: {estimated_fps:.1f}
            - 処理時間: {frame_processing_time*1000:.1f}ms
            """
            stats_placeholder.markdown(stats_info)
        
        frame_count += 1
        
        # フレームレート制御（最大30fps）
        sleep_time = max(0, 1/30 - frame_processing_time)
        if sleep_time > 0:
            time.sleep(sleep_time)
    
    cap.release()

def video_file_processing(video_path, processor, confidence_threshold, display_placeholder, stats_placeholder, control_state):
    """動画ファイルのリアルタイム処理"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        st.error("動画ファイルを開けませんでした")
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_time = 1.0 / fps if fps > 0 else 1.0 / 30
    
    frame_count = 0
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
        
        processed_frame, tracked_objects, stats = processor.process_frame(
            frame.copy(), confidence_threshold
        )
        
        frame_processing_time = time.time() - frame_start
        processing_times.append(frame_processing_time)
        
        display_placeholder.image(
            processed_frame, 
            channels="BGR", 
            caption=f"フレーム {frame_count + 1}/{total_frames}",
            use_column_width=True
        )
        
        if len(processing_times) > 0:
            avg_processing_time = np.mean(processing_times[-30:])
            estimated_fps = 1.0 / avg_processing_time if avg_processing_time > 0 else 0
            
            progress = (frame_count + 1) / total_frames * 100
            stats_info = f"""
            **📊 処理統計:**
            - 進行状況: {progress:.1f}%
            - 追跡中: {stats['total_tracks']} オブジェクト
            - 検出数: {stats['total_detections']}
            - FPS: {estimated_fps:.1f}
            - 処理時間: {frame_processing_time*1000:.1f}ms
            """
            stats_placeholder.markdown(stats_info)
        
        frame_count += 1
        
        sleep_time = max(0, frame_time - frame_processing_time)
        if sleep_time > 0:
            time.sleep(sleep_time)
    
    cap.release()

def main():
    st.title("📹 DeepSORT ライブトラッキング")
    st.markdown("ウェブカメラまたは動画ファイルからリアルタイムでオブジェクトトラッキングを実行")
    
    if not DEEP_SORT_AVAILABLE:
        st.error("必要なパッケージがインストールされていません")
        st.code("uv sync", language="bash")
        st.stop()
    
    # プロセッサーを初期化
    if 'processor' not in st.session_state:
        st.session_state.processor = VideoProcessor()
    
    # サイドバー設定
    with st.sidebar:
        st.header("⚙️ 設定")
        
        input_source = st.radio(
            "📷 入力ソース選択:",
            ["動画ファイル", "ウェブカメラ"],
            help="処理する映像の入力源を選択"
        )
        
        confidence_threshold = st.slider(
            "🎯 検出信頼度閾値", 
            min_value=0.1, 
            max_value=1.0, 
            value=0.5, 
            step=0.1,
            help="この値以上の信頼度を持つ検出のみを表示"
        )
        
        st.subheader("🎮 再生オプション")
        if input_source == "動画ファイル":
            loop_video = st.checkbox("ループ再生", value=True)
        
        st.subheader("🎨 表示オプション")
        show_detection_count = st.checkbox("検出数表示", value=True)
        show_fps = st.checkbox("FPS表示", value=True)
        
        # モデル読み込み
        if st.button("🤖 モデルを読み込み", type="primary"):
            with st.spinner("モデルを読み込み中..."):
                if st.session_state.processor.load_models():
                    st.success("✅ モデルの読み込み完了!")
                else:
                    st.error("❌ モデルの読み込みに失敗")
    
    # メインエリア
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("🔴 リアルタイム処理結果")
        display_placeholder = st.empty()
    
    with col2:
        st.subheader("📈 統計情報")
        stats_placeholder = st.empty()
        
        st.subheader("🎮 制御パネル")
        
        # 制御状態の初期化
        if 'control_state' not in st.session_state:
            st.session_state.control_state = {
                'playing': False,
                'recording': False,
                'loop': True
            }
        
        if input_source == "ウェブカメラ":
            col_start, col_stop = st.columns(2)
            
            with col_start:
                if st.button("🔴 録画開始", type="primary", use_container_width=True):
                    if st.session_state.processor.yolo_model is not None:
                        st.session_state.control_state['recording'] = True
                        threading.Thread(
                            target=webcam_capture,
                            args=(st.session_state.processor, confidence_threshold, display_placeholder, stats_placeholder, st.session_state.control_state),
                            daemon=True
                        ).start()
                        st.success("ライブ録画を開始!")
                    else:
                        st.warning("先にモデルを読み込んでください")
            
            with col_stop:
                if st.button("⏹️ 録画停止", use_container_width=True):
                    st.session_state.control_state['recording'] = False
                    st.info("録画を停止しました")
        
        else:  # 動画ファイル
            uploaded_file = st.file_uploader(
                "📹 動画ファイルを選択",
                type=['mp4', 'avi', 'mov', 'mkv']
            )
            
            if uploaded_file is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                    tmp_file.write(uploaded_file.read())
                    tmp_file_path = tmp_file.name
                
                col_play, col_stop = st.columns(2)
                
                with col_play:
                    if st.button("▶️ 再生開始", type="primary", use_container_width=True):
                        if st.session_state.processor.yolo_model is not None:
                            st.session_state.control_state['playing'] = True
                            st.session_state.control_state['loop'] = loop_video if 'loop_video' in locals() else True
                            
                            threading.Thread(
                                target=video_file_processing,
                                args=(tmp_file_path, st.session_state.processor, confidence_threshold, display_placeholder, stats_placeholder, st.session_state.control_state),
                                daemon=True
                            ).start()
                            st.success("動画処理を開始!")
                        else:
                            st.warning("先にモデルを読み込んでください")
                
                with col_stop:
                    if st.button("⏹️ 再生停止", use_container_width=True):
                        st.session_state.control_state['playing'] = False
                        st.info("再生を停止しました")
                
                # 動画プレビュー
                with st.expander("📹 元動画プレビュー"):
                    st.video(uploaded_file)
    
    # 使用方法とヒント
    with st.expander("💡 使用方法とヒント", expanded=False):
        st.markdown("""
        ### 🚀 基本的な使用方法:
        
        #### ウェブカメラモード:
        1. **入力ソース**: "ウェブカメラ" を選択
        2. **モデル読み込み**: サイドバーの "モデルを読み込み" ボタンをクリック
        3. **録画開始**: "録画開始" ボタンでリアルタイム処理開始
        4. **停止**: "録画停止" ボタンで終了
        
        #### 動画ファイルモード:
        1. **入力ソース**: "動画ファイル" を選択
        2. **ファイル選択**: 動画ファイルをアップロード
        3. **モデル読み込み**: サイドバーの "モデルを読み込み" ボタンをクリック
        4. **再生開始**: "再生開始" ボタンで処理開始
        
        ### 🎯 機能詳細:
        - **カラフルなトラッキング**: 各オブジェクトに異なる色を割り当て
        - **中心点表示**: 追跡オブジェクトの中心を点で表示
        - **リアルタイム統計**: FPS、検出数、追跡数をリアルタイム表示
        - **動的設定**: 処理中でも信頼度閾値を調整可能
        
        ### 🔧 パフォーマンス最適化のヒント:
        - **解像度**: ウェブカメラは640x480に設定済み
        - **フレームレート**: 最大30fpsに制限
        - **信頼度閾値**: 高い値に設定すると処理が軽くなります
        """)

if __name__ == "__main__":
    main()