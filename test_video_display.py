"""
動画のフレーム表示テスト
リアルタイム処理の問題を特定するためのシンプルテスト
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import time
import os

st.set_page_config(
    page_title="動画フレーム表示テスト",
    page_icon="🎬",
    layout="wide"
)

def main():
    st.title("🎬 動画フレーム表示テスト")
    st.markdown("動画をフレームごとに表示してリアルタイム処理をテストします")
    
    # ファイルアップロード
    uploaded_file = st.file_uploader(
        "動画ファイルを選択",
        type=['mp4', 'avi', 'mov', 'mkv']
    )
    
    if uploaded_file is not None:
        # 一時ファイル作成
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_file_path = tmp_file.name
        
        st.success(f"✅ ファイルが読み込まれました: {uploaded_file.name}")
        
        # テストオプション
        col1, col2 = st.columns(2)
        
        with col1:
            frame_skip = st.slider("フレーム間隔", 1, 10, 1)
            max_frames = st.slider("最大フレーム数", 10, 300, 100)
        
        with col2:
            show_info = st.checkbox("フレーム情報表示", True)
            add_shapes = st.checkbox("テスト図形描画", True)
        
        # 処理開始ボタン
        if st.button("🎬 フレーム表示開始", type="primary"):
            
            # OpenCVで動画を開く
            cap = cv2.VideoCapture(tmp_file_path)
            
            if not cap.isOpened():
                st.error("❌ 動画ファイルが開けません")
                return
            
            # 動画情報取得
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            st.info(f"📹 動画情報: {width}×{height}, {fps:.1f}FPS, {total_frames}フレーム")
            
            # 表示エリア作成
            col_video, col_stats = st.columns([3, 1])
            
            with col_video:
                st.subheader("🎥 フレーム表示")
                frame_placeholder = st.empty()
            
            with col_stats:
                st.subheader("📊 統計")
                stats_placeholder = st.empty()
                progress_placeholder = st.empty()
            
            # フレーム処理ループ
            frame_count = 0
            displayed_frames = 0
            processing_times = []
            
            while frame_count < min(total_frames, max_frames):
                ret, frame = cap.read()
                
                if not ret:
                    st.warning("⚠️ フレームの読み取りに失敗")
                    break
                
                # フレーム間隔チェック
                if frame_count % frame_skip == 0:
                    start_time = time.time()
                    
                    # テスト図形を描画
                    if add_shapes:
                        # ランダムな矩形を描画
                        x = np.random.randint(50, width - 100)
                        y = np.random.randint(50, height - 100)
                        color = (0, 255, 0)  # 緑色
                        
                        cv2.rectangle(frame, (x, y), (x + 80, y + 60), color, 3)
                        cv2.putText(
                            frame, 
                            f"Test Object", 
                            (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 
                            0.7, 
                            color, 
                            2
                        )
                        
                        # 中心点
                        center = (x + 40, y + 30)
                        cv2.circle(frame, center, 5, color, -1)
                    
                    # フレーム情報を描画
                    if show_info:
                        info_text = f"Frame: {frame_count + 1}/{total_frames}"
                        cv2.putText(
                            frame, 
                            info_text, 
                            (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 
                            1.0, 
                            (255, 255, 255), 
                            2
                        )
                        cv2.putText(
                            frame, 
                            info_text, 
                            (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 
                            1.0, 
                            (0, 0, 0), 
                            1
                        )
                    
                    # フレーム表示
                    frame_placeholder.image(
                        frame,
                        channels="BGR",
                        caption=f"フレーム {frame_count + 1} / {total_frames}",
                        use_column_width=True
                    )
                    
                    processing_time = time.time() - start_time
                    processing_times.append(processing_time)
                    displayed_frames += 1
                    
                    # 統計更新
                    if processing_times:
                        avg_time = np.mean(processing_times[-10:])
                        estimated_fps = 1.0 / avg_time if avg_time > 0 else 0
                        
                        stats_text = f"""
                        **処理統計:**
                        - 表示フレーム: {displayed_frames}
                        - 処理時間: {processing_time*1000:.1f}ms
                        - 推定FPS: {estimated_fps:.1f}
                        - 平均処理時間: {avg_time*1000:.1f}ms
                        """
                        stats_placeholder.markdown(stats_text)
                    
                    # 進行状況
                    progress = (frame_count + 1) / min(total_frames, max_frames)
                    progress_placeholder.progress(progress)
                    
                    # 少し待機
                    time.sleep(0.03)  # 約30fps相当
                
                frame_count += 1
            
            cap.release()
            
            # 最終結果
            if processing_times:
                st.success("🎉 フレーム表示テスト完了!")
                
                avg_time = np.mean(processing_times)
                max_time = np.max(processing_times)
                min_time = np.min(processing_times)
                
                st.markdown(f"""
                ### 📈 最終統計:
                - 総フレーム数: {frame_count}
                - 表示フレーム数: {displayed_frames}
                - 平均処理時間: {avg_time*1000:.1f}ms
                - 最大処理時間: {max_time*1000:.1f}ms
                - 最小処理時間: {min_time*1000:.1f}ms
                - 平均FPS: {1.0/avg_time:.1f}
                """)
            
        # クリーンアップ
        try:
            os.unlink(tmp_file_path)
        except:
            pass

if __name__ == "__main__":
    main()