import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import time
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
    
    # YOLOで物体検出
    results = yolo_model(frame, verbose=False)
    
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
    
    # DeepSORTでトラッキング
    tracks = deepsort_tracker.update_tracks(detections, frame=frame)
    
    # トラッキング結果を描画
    tracked_objects = []
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    
    for track in tracks:
        if not track.is_confirmed():
            continue
        
        track_id = track.track_id
        ltrb = track.to_ltrb()
        
        x1, y1, x2, y2 = map(int, ltrb)
        # track_idを整数に変換してからmodulo演算
        color_index = hash(str(track_id)) % len(colors)
        color = colors[color_index]
        
        # バウンディングボックスを描画
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            frame, 
            f"ID: {track_id}", 
            (x1, y1 - 10), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.8, 
            color, 
            2
        )
        
        # 中心点を描画
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        cv2.circle(frame, center, 5, color, -1)
        
        tracked_objects.append({
            'id': track_id,
            'bbox': [x1, y1, x2, y2],
            'center': center
        })
    
    return frame, tracked_objects

def main():
    st.title("🎯 DeepSORT リアルタイムオブジェクトトラッキング")
    st.markdown("動画をアップロードしてフレームごとにリアルタイム処理を実行します")
    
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
        
        process_every_n_frames = st.slider(
            "処理フレーム間隔",
            min_value=1,
            max_value=10,
            value=1,
            help="N フレームごとに処理（高速化用）"
        )
        
        st.subheader("🎮 再生制御")
        loop_video = st.checkbox("ループ再生", value=True)
        show_original = st.checkbox("元動画も表示", value=False)
    
    # ファイルアップロード
    uploaded_file = st.file_uploader(
        "📹 動画ファイルを選択してください",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="対応形式: MP4, AVI, MOV, MKV"
    )
    
    if uploaded_file is not None:
        # 一時ファイルに保存
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_file_path = tmp_file.name
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.subheader("🔴 リアルタイム処理結果")
            
            # 処理開始ボタン
            if st.button("🚀 リアルタイム処理開始", type="primary"):
                
                # モデル読み込み
                with st.spinner("モデルを読み込み中..."):
                    yolo_model, deepsort_tracker = load_models()
                
                if yolo_model is None or deepsort_tracker is None:
                    st.error("モデルの読み込みに失敗しました")
                    return
                
                # 動画読み込み
                cap = cv2.VideoCapture(tmp_file_path)
                
                if not cap.isOpened():
                    st.error("動画ファイルを開けませんでした")
                    return
                
                # 動画情報取得
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                st.info(f"動画情報: {width}x{height}, {fps:.1f} FPS, {total_frames} フレーム")
                
                # プレースホルダー作成
                frame_placeholder = st.empty()
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                frame_count = 0
                processing_times = []
                tracked_objects_history = []
                
                # 停止ボタン用のセッション状態
                if 'stop_processing' not in st.session_state:
                    st.session_state.stop_processing = False
                
                # フレームごと処理ループ
                while True:
                    ret, frame = cap.read()
                    
                    if not ret:
                        if loop_video and frame_count > 0:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            frame_count = 0
                            continue
                        else:
                            break
                    
                    # フレーム間隔処理
                    if frame_count % process_every_n_frames != 0:
                        frame_count += 1
                        continue
                    
                    # 処理時間測定開始
                    start_time = time.time()
                    
                    # フレーム処理
                    processed_frame, tracked_objects = process_frame(
                        frame.copy(), yolo_model, deepsort_tracker, confidence_threshold
                    )
                    
                    processing_time = time.time() - start_time
                    processing_times.append(processing_time)
                    tracked_objects_history.append(len(tracked_objects))
                    
                    # フレーム表示
                    frame_placeholder.image(
                        processed_frame,
                        channels="BGR",
                        caption=f"フレーム {frame_count + 1}/{total_frames} - 追跡中: {len(tracked_objects)} オブジェクト",
                        use_column_width=True
                    )
                    
                    # 進行状況更新
                    progress = (frame_count + 1) / total_frames
                    progress_bar.progress(min(progress, 1.0))
                    
                    # ステータス更新
                    avg_processing_time = np.mean(processing_times[-10:]) if processing_times else 0
                    estimated_fps = 1.0 / avg_processing_time if avg_processing_time > 0 else 0
                    
                    status_text.markdown(f"""
                    **📊 処理統計:**
                    - フレーム: {frame_count + 1}/{total_frames} ({progress*100:.1f}%)
                    - 追跡オブジェクト: {len(tracked_objects)}
                    - 処理FPS: {estimated_fps:.1f}
                    - 処理時間: {processing_time*1000:.1f}ms
                    """)
                    
                    frame_count += 1
                    
                    # 少し待機（UIの更新を許可）
                    time.sleep(0.01)
                    
                    # 最大フレーム数制限（デモ用）
                    if frame_count >= total_frames:
                        if loop_video:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            frame_count = 0
                            continue
                        else:
                            break
                
                cap.release()
                st.success("🎉 処理完了！")
                
                # 処理統計表示
                if processing_times:
                    avg_time = np.mean(processing_times)
                    max_time = np.max(processing_times)
                    min_time = np.min(processing_times)
                    avg_fps = 1.0 / avg_time if avg_time > 0 else 0
                    
                    st.markdown(f"""
                    ### 📈 最終統計:
                    - 処理フレーム数: {len(processing_times)}
                    - 平均処理時間: {avg_time*1000:.1f}ms
                    - 最大処理時間: {max_time*1000:.1f}ms  
                    - 最小処理時間: {min_time*1000:.1f}ms
                    - 平均処理FPS: {avg_fps:.1f}
                    - 平均追跡オブジェクト数: {np.mean(tracked_objects_history):.1f}
                    """)
        
        with col2:
            st.subheader("📊 動画情報")
            
            # 動画情報を表示
            cap_info = cv2.VideoCapture(tmp_file_path)
            if cap_info.isOpened():
                width = int(cap_info.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap_info.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap_info.get(cv2.CAP_PROP_FPS)
                frame_count = int(cap_info.get(cv2.CAP_PROP_FRAME_COUNT))
                duration = frame_count / fps if fps > 0 else 0
                
                st.markdown(f"""
                **動画仕様:**
                - 解像度: {width}×{height}
                - フレームレート: {fps:.1f} FPS
                - 総フレーム数: {frame_count}
                - 長さ: {duration:.1f}秒
                """)
                cap_info.release()
            
            if show_original:
                st.subheader("📹 元動画")
                st.video(uploaded_file)
        
        # 使用方法
        with st.expander("❓ 使用方法", expanded=False):
            st.markdown("""
            ### 🚀 リアルタイム処理の使い方:
            1. **動画アップロード**: 上記でファイルを選択
            2. **設定調整**: サイドバーで各種パラメータを調整
            3. **処理開始**: "リアルタイム処理開始"ボタンをクリック
            4. **リアルタイム表示**: フレームごとの処理結果をリアルタイム表示
            5. **統計確認**: 処理完了後に詳細統計を表示
            
            ### ⚡ パフォーマンス最適化:
            - **フレーム間隔**: 処理を間引いて高速化
            - **信頼度閾値**: 高い値で処理負荷軽減
            - **ループ再生**: 継続的なテスト実行
            """)
        
        # クリーンアップ
        try:
            os.unlink(tmp_file_path)
        except:
            pass

if __name__ == "__main__":
    main()