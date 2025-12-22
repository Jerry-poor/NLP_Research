#!/usr/bin/env python3
"""
简化版检查点监控脚本
专为训练过程中的实时磁盘空间管理设计
"""

import os
import time
import zipfile
import shutil
from pathlib import Path
import argparse

def monitor_checkpoints(checkpoint_dir, max_checkpoints=1, check_interval=60):
    """
    监控检查点目录，自动压缩和清理旧检查点
    
    Args:
        checkpoint_dir: 检查点目录
        max_checkpoints: 最大保留检查点数量（现在固定为1）
        check_interval: 检查间隔（秒）
    """
    checkpoint_path = Path(checkpoint_dir)
    backup_dir = checkpoint_path.parent / "checkpoint_backups"
    backup_dir.mkdir(exist_ok=True)
    
    print(f"🔍 开始监控: {checkpoint_dir}")
    print(f"📊 只保留最新检查点: {max_checkpoints}")
    print(f"⏰ 检查间隔: {check_interval}秒")
    
    while True:
        try:
            # 获取所有检查点文件夹
            checkpoint_folders = []
            for item in checkpoint_path.iterdir():
                if item.is_dir() and (item.name.startswith("checkpoint-") or item.name == "final"):
                    checkpoint_folders.append(item)
            
            # 按检查点步数排序（最新的在最后）
            checkpoint_folders.sort(key=lambda x: get_checkpoint_step(x.name))
            
            # 如果检查点数量超过1个，处理除最新之外的所有检查点
            if len(checkpoint_folders) > max_checkpoints:
                for checkpoint_folder in checkpoint_folders[:-max_checkpoints]:
                    if process_checkpoint(checkpoint_folder, backup_dir):
                        print(f"✅ 成功处理: {checkpoint_folder.name}")
                    else:
                        print(f"⚠️ 处理失败: {checkpoint_folder.name}")
            
            time.sleep(check_interval)
            
        except KeyboardInterrupt:
            print("\n⏹️ 监控已停止")
            break
        except Exception as e:
            print(f"❌ 监控错误: {e}")
            time.sleep(check_interval)

def get_checkpoint_step(folder_name):
    """提取检查点步数用于排序"""
    if folder_name == "final":
        return float('inf')
    try:
        return int(folder_name.split("-")[1])
    except:
        return 0

def process_checkpoint(checkpoint_folder, backup_dir):
    """处理单个检查点：只压缩推理必需文件，删除训练文件"""
    try:
        # 推理必需的文件列表
        inference_files = [
            "config.json",
            "model.safetensors", "model-*.safetensors",
            "pytorch_model.bin", "pytorch_model-*.bin",
            "tokenizer_config.json",
            "vocab.json", "merges.txt",
            "special_tokens_map.json", "tokenizer.json",
            "generation_config.json"
        ]
        
        # 训练相关文件（直接删除）
        training_files = [
            "optimizer.pt", "scheduler.pt",
            "training_args.bin", "trainer_state.json",
            "rng_state.pth"
        ]
        
        # 创建zip文件名
        zip_name = f"{checkpoint_folder.name}.zip"
        zip_path = backup_dir / zip_name
        
        # 创建zip文件（只包含推理必需文件）
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for pattern in inference_files:
                for file_path in checkpoint_folder.glob(pattern):
                    if file_path.is_file():
                        arcname = file_path.relative_to(checkpoint_folder)
                        zipf.write(file_path, arcname)
                        print(f"📦 压缩推理文件: {arcname}")
        
        # 删除训练相关文件
        for pattern in training_files:
            for file_path in checkpoint_folder.glob(pattern):
                if file_path.is_file():
                    file_path.unlink()
                    print(f"🗑️ 删除训练文件: {file_path.name}")
        
        # 删除原始文件夹
        shutil.rmtree(checkpoint_folder)
        
        print(f"✅ 检查点处理完成: {zip_path.name} ({get_file_size(zip_path)})")
        return True
        
    except Exception as e:
        print(f"❌ 处理失败 {checkpoint_folder.name}: {e}")
        return False

def get_file_size(file_path):
    """获取文件大小（人类可读格式）"""
    size = file_path.stat().st_size
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"

def main():
    parser = argparse.ArgumentParser(description="简化版检查点监控")
    parser.add_argument("--checkpoint-dir", required=True, 
                       help="检查点目录路径")
    parser.add_argument("--max-checkpoints", type=int, default=1,
                       help="最大保留检查点数量（默认：1，只保留最新检查点）")
    parser.add_argument("--interval", type=int, default=60,
                       help="检查间隔（秒，默认：60）")
    
    args = parser.parse_args()
    
    # 验证目录存在
    if not os.path.exists(args.checkpoint_dir):
        print(f"❌ 目录不存在: {args.checkpoint_dir}")
        return
    
    # 确保最大检查点数量为1
    if args.max_checkpoints != 1:
        print("⚠️  注意：最大检查点数量已强制设置为1")
    
    monitor_checkpoints(args.checkpoint_dir, 1, args.interval)

if __name__ == "__main__":
    main()