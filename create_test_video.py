"""
テスト用動画を生成するスクリプト
移動する矩形を含む簡単なテスト動画を作成します
"""

import cv2
import numpy as np
import os

def create_test_video(output_path="test_video.mp4", duration=10, fps=30):
    """
    テスト用動画を作成
    
    Args:
        output_path (str): 出力ファイルパス
        duration (int): 動画の長さ（秒）
        fps (int): フレームレート
    """
    # 動画の設定
    width, height = 640, 480
    total_frames = duration * fps
    
    # VideoWriterの設定
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # 移動するオブジェクトの初期設定
    objects = [
        {
            'pos': [50, 50],
            'velocity': [2, 1],
            'size': [80, 60],
            'color': (0, 255, 0)  # 緑
        },
        {
            'pos': [200, 300],
            'velocity': [-1.5, -2],
            'size': [60, 60],
            'color': (255, 0, 0)  # 青
        },
        {
            'pos': [400, 100],
            'velocity': [1, 2.5],
            'size': [70, 50],
            'color': (0, 0, 255)  # 赤
        }
    ]
    
    print(f"テスト動画を作成中... ({total_frames}フレーム)")
    
    for frame_num in range(total_frames):
        # 黒い背景を作成
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 各オブジェクトを描画
        for obj in objects:
            # 位置を更新
            obj['pos'][0] += obj['velocity'][0]
            obj['pos'][1] += obj['velocity'][1]
            
            # 境界でバウンド
            if obj['pos'][0] <= 0 or obj['pos'][0] + obj['size'][0] >= width:
                obj['velocity'][0] *= -1
            if obj['pos'][1] <= 0 or obj['pos'][1] + obj['size'][1] >= height:
                obj['velocity'][1] *= -1
            
            # 位置を境界内にクランプ
            obj['pos'][0] = max(0, min(width - obj['size'][0], obj['pos'][0]))
            obj['pos'][1] = max(0, min(height - obj['size'][1], obj['pos'][1]))
            
            # 矩形を描画
            top_left = (int(obj['pos'][0]), int(obj['pos'][1]))
            bottom_right = (
                int(obj['pos'][0] + obj['size'][0]),
                int(obj['pos'][1] + obj['size'][1])
            )
            
            cv2.rectangle(frame, top_left, bottom_right, obj['color'], -1)
            
            # 枠線を描画
            cv2.rectangle(frame, top_left, bottom_right, (255, 255, 255), 2)
        
        # フレーム番号を描画
        cv2.putText(
            frame, 
            f"Frame: {frame_num + 1}/{total_frames}", 
            (10, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.7, 
            (255, 255, 255), 
            2
        )
        
        # 進行状況を表示
        if (frame_num + 1) % (fps * 2) == 0:  # 2秒ごとに進行状況を表示
            progress = (frame_num + 1) / total_frames * 100
            print(f"進行状況: {progress:.1f}%")
        
        # フレームを書き出し
        out.write(frame)
    
    # リソースを解放
    out.release()
    cv2.destroyAllWindows()
    
    print(f"テスト動画が作成されました: {output_path}")
    print(f"動画の詳細:")
    print(f"  - 解像度: {width}x{height}")
    print(f"  - フレームレート: {fps} FPS")
    print(f"  - 長さ: {duration}秒")
    print(f"  - 総フレーム数: {total_frames}")
    print(f"  - ファイルサイズ: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")

def main():
    """メイン関数"""
    print("=== テスト動画生成スクリプト ===")
    print("移動する3つの矩形を含むテスト動画を作成します")
    
    # テスト動画を作成
    create_test_video()
    
    print("\n使用方法:")
    print("1. Streamlitアプリを起動: uv run streamlit run app.py")
    print("2. 作成された test_video.mp4 をアップロード")
    print("3. トラッキングを実行")

if __name__ == "__main__":
    main()