import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import os
import sys
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
# 添加路径以便导入其他模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import ResNetAutoencoder
from utils.data_handler import MTLDataset, get_dataloader
from utils.loss_handler import MultiTaskUncertaintyLoss, MTLLossHandler
from utils.utils import Config

def plot_training_curves(hist, save_dir="./training_logs"):
    """
    绘制训练过程中的各种曲线
    """
    os.makedirs(save_dir, exist_ok=True)
    epochs = hist['epoch']
    
    # 1. 绘制训练和验证的总损失曲线
    plt.figure(figsize=(12, 6))
    plt.plot(epochs, hist['train_loss'], 'b-', linewidth=2, label='Train Loss', marker='o', markersize=3, markevery=max(1, len(epochs)//20))
    plt.plot(epochs, hist['val_loss'], 'r-', linewidth=2, label='Val Loss', marker='s', markersize=3, markevery=max(1, len(epochs)//20))
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training and Validation Loss', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_train_val.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'loss_train_val.png')}")
    
    # 2. 绘制三个任务的loss曲线（分开保存）
    # Semantic Loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, hist['loss_semantic'], 'b-', linewidth=2, label='Semantic Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Semantic Segmentation Loss', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_semantic.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'loss_semantic.png')}")
    
    # Instance Loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, hist['loss_instance'], 'g-', linewidth=2, label='Instance Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Instance Segmentation Loss', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_instance.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'loss_instance.png')}")
    
    # Disparity Loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, hist['loss_disparity'], 'r-', linewidth=2, label='Disparity Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Disparity Estimation Loss', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_disparity.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'loss_disparity.png')}")
    
    # All task losses in one plot
    plt.figure(figsize=(12, 6))
    plt.plot(epochs, hist['loss_semantic'], 'b-', linewidth=2, label='Semantic', marker='o', markersize=3, markevery=max(1, len(epochs)//20))
    plt.plot(epochs, hist['loss_instance'], 'g-', linewidth=2, label='Instance', marker='s', markersize=3, markevery=max(1, len(epochs)//20))
    plt.plot(epochs, hist['loss_disparity'], 'r-', linewidth=2, label='Disparity', marker='^', markersize=3, markevery=max(1, len(epochs)//20))
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('All Task Losses', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11, loc='best')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_all_tasks.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'loss_all_tasks.png')}")
    
    # 3. 绘制三个任务的权重变化曲线（三条线在一个图中）
    plt.figure(figsize=(12, 6))
    plt.plot(epochs, hist['weight_semantic'], 'b-', linewidth=2, label='Semantic Weight', marker='o', markersize=3, markevery=max(1, len(epochs)//20))
    plt.plot(epochs, hist['weight_instance'], 'g-', linewidth=2, label='Instance Weight', marker='s', markersize=3, markevery=max(1, len(epochs)//20))
    plt.plot(epochs, hist['weight_disparity'], 'r-', linewidth=2, label='Disparity Weight', marker='^', markersize=3, markevery=max(1, len(epochs)//20))
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Weight (1/σ²)', fontsize=12)
    plt.title('Task Weights Evolution (Automatic Weighted Loss)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11, loc='best')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'weights_all_tasks.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'weights_all_tasks.png')}")
    
    # 4. 绘制三个任务的不确定性参数学习曲线（分开保存）
    # Semantic Uncertainty
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, hist['uncertainty_semantic'], 'b-', linewidth=2, label='Semantic σ²')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Uncertainty Parameter (σ²)', fontsize=12)
    plt.title('Semantic Task Uncertainty Parameter', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'uncertainty_semantic.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'uncertainty_semantic.png')}")
    
    # Instance Uncertainty
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, hist['uncertainty_instance'], 'g-', linewidth=2, label='Instance σ²')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Uncertainty Parameter (σ²)', fontsize=12)
    plt.title('Instance Task Uncertainty Parameter', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'uncertainty_instance.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'uncertainty_instance.png')}")
    
    # Disparity Uncertainty
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, hist['uncertainty_disparity'], 'r-', linewidth=2, label='Disparity σ²')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Uncertainty Parameter (σ²)', fontsize=12)
    plt.title('Disparity Task Uncertainty Parameter', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'uncertainty_disparity.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'uncertainty_disparity.png')}")
    
    # 额外：绘制所有不确定性参数在一个图中（便于对比）
    plt.figure(figsize=(12, 6))
    plt.plot(epochs, hist['uncertainty_semantic'], 'b-', linewidth=2, label='Semantic σ²', marker='o', markersize=3, markevery=max(1, len(epochs)//20))
    plt.plot(epochs, hist['uncertainty_instance'], 'g-', linewidth=2, label='Instance σ²', marker='s', markersize=3, markevery=max(1, len(epochs)//20))
    plt.plot(epochs, hist['uncertainty_disparity'], 'r-', linewidth=2, label='Disparity σ²', marker='^', markersize=3, markevery=max(1, len(epochs)//20))
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Uncertainty Parameter (σ²)', fontsize=12)
    plt.title('All Tasks Uncertainty Parameters', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11, loc='best')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'uncertainty_all_tasks.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'uncertainty_all_tasks.png')}")
    
    # 5. 绘制学习率变化曲线
    if 'learning_rate' in hist and len(hist['learning_rate']) > 0:
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, hist['learning_rate'], 'purple', linewidth=2, label='Learning Rate')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Learning Rate', fontsize=12)
        plt.title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=11)
        plt.yscale('log')  # 使用对数刻度
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'learning_rate.png'), dpi=150)
        plt.close()
        print(f"✓ 已保存: {os.path.join(save_dir, 'learning_rate.png')}")
    
    print(f"\n所有训练曲线已保存到: {save_dir}")

def train_one_epoch(model, dataloader, optimizer, loss_handler, device, epoch):
    model.train()
    total_loss_sum = 0
    task_loss_sums = [0, 0, 0]  # 记录各任务损失
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device)
        targets = [t.to(device) for t in targets]
        
        # 前向传播
        outputs = model(images)
        
        # 计算各任务损失
        total_loss, task_losses = loss_handler.get_total_loss(outputs, targets)
        
        
        # 反向传播
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        uncertainties = loss_handler.multi_loss.get_uncertainties()
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{total_loss.item():.4f}',
            'l_loss': f'{task_losses[0].item():.4f}',
            'i_loss': f'{task_losses[1].item():.4f}',
            'd_loss': f'{task_losses[2].item():.4f}',
            'σ²': f'{uncertainties[0]:.2f}, {uncertainties[1]:.2f}, {uncertainties[2]:.2f}'
        })
    
    avg_total_loss = total_loss_sum / len(dataloader)
    avg_task_losses = [loss_sum / len(dataloader) for loss_sum in task_loss_sums]
    
    return avg_total_loss, avg_task_losses

def validate(model, dataloader, loss_handler, device, epoch):
    """验证函数"""
    model.eval()
    total_loss_sum = 0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f"Validating")
        for batch_idx, (images, targets) in enumerate(pbar):
            images = images.to(device)
            targets = [t.to(device) for t in targets]
            
            outputs = model(images)
            total_loss, task_losses = loss_handler.get_total_loss(outputs, targets)
            
            total_loss_sum += total_loss.item()
            pbar.set_postfix({'val_loss': f'{total_loss.item():.4f}'})
    
    return total_loss_sum / len(dataloader)

def main():
    # 创建配置
    config = Config()
    
    # 创建必要的目录
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    
    # 设备
    device = torch.device(config.device)
    print(f"Using device: {device}")
    
    # 检查CUDA
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # 模型
    print("\nCreating model...")
    model = ResNetAutoencoder(num_classes_list=[34, 2, 1], num_decoders=3).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    # 多任务不确定性损失
    loss_handler = MTLLossHandler(config)
    multi_loss = loss_handler.multi_loss
    
    # 优化器 (包含模型参数和不确定性参数)
    optimizer = optim.Adam([
        {'params': model.parameters()},
        {'params': multi_loss.parameters()}
    ], lr=config.learning_rate)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    
    # 数据加载器
    print("\nLoading data...")
    try:
        train_loader = get_dataloader(
            config.data_root, 
            set_name='train', 
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            config=config
        )
        
        val_loader = get_dataloader(
            config.data_root,
            set_name='val',
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            config=config
        )
        
        print(f"Train samples: {len(train_loader.dataset)}")
        print(f"Val samples: {len(val_loader.dataset)}")
        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
    except Exception as e:
        print(f"Error loading data: {e}")
        print("Please check if processed_data directory exists and contains the required files.")
        return
    
    # 加载检查点（如果存在）
    start_epoch = 0
    best_val_loss = float('inf')
    checkpoint_path = os.path.join(config.checkpoint_dir, 'latest.pth')
    if os.path.exists(checkpoint_path):
        print(f"\nLoading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        multi_loss.load_state_dict(checkpoint['multi_loss_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        print(f"Resuming from epoch {start_epoch}")
    
    # 训练历史记录
    hist = {
        'epoch': [],
        'train_loss': [],
        'val_loss': [],
        'loss_semantic': [],
        'loss_instance': [],
        'loss_disparity': [],
        'weight_semantic': [],
        'weight_instance': [],
        'weight_disparity': [],
        'uncertainty_semantic': [],
        'uncertainty_instance': [],
        'uncertainty_disparity': [],
        'learning_rate': [],
    }
    
    # 训练循环
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)
    
    for epoch in range(start_epoch, config.num_epochs):
        print(f"\nEpoch {epoch+1}/{config.num_epochs}")
        print("-" * 60)
        
        # 训练
        train_loss, train_task_losses = train_one_epoch(model, train_loader, optimizer, loss_handler, device, epoch)
        
        # 验证
        val_loss = validate(model, val_loader, loss_handler, device, epoch)
        
        # 学习率调度
        scheduler.step()
        
        # 记录训练历史
        with torch.no_grad():
            uncertainties = loss_handler.multi_loss.get_uncertainties()
            weights = loss_handler.multi_loss.get_weights()
            
            hist['epoch'].append(epoch + 1)
            hist['train_loss'].append(train_loss)
            hist['val_loss'].append(val_loss)
            hist['loss_semantic'].append(train_task_losses[0])
            hist['loss_instance'].append(train_task_losses[1])
            hist['loss_disparity'].append(train_task_losses[2])
            hist['weight_semantic'].append(weights[0])
            hist['weight_instance'].append(weights[1])
            hist['weight_disparity'].append(weights[2])
            hist['uncertainty_semantic'].append(uncertainties[0])
            hist['uncertainty_instance'].append(uncertainties[1])
            hist['uncertainty_disparity'].append(uncertainties[2])
            hist['learning_rate'].append(optimizer.param_groups[0]['lr'])
        
        # 打印统计信息
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"  Task Losses:")
        print(f"    Semantic:  {train_task_losses[0]:.4f}, weight {weights[0]:.4f}")
        print(f"    Instance:  {train_task_losses[1]:.4f}, weight {weights[1]:.4f}")
        print(f"    Disparity: {train_task_losses[2]:.4f}, weight {weights[2]:.4f}")
        print(f"  Uncertainties (σ²):")
        print(f"    Label:    {uncertainties[0]:.4f}")
        print(f"    Instance: {uncertainties[1]:.4f}")
        print(f"    Disp:     {uncertainties[2]:.4f}")
        
        # 保存检查点
        checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'multi_loss_state_dict': multi_loss.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'best_val_loss': best_val_loss,
        }
        
        if (epoch + 1) % config.save_interval == 0:
            save_path = os.path.join(config.checkpoint_dir, f'epoch_{epoch+1}.pth')
            torch.save(checkpoint, save_path)
            print(f"  Checkpoint saved: {save_path}")
        
        # 保存最新模型
        torch.save(checkpoint, os.path.join(config.checkpoint_dir, 'latest.pth'))
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint['best_val_loss'] = best_val_loss
            torch.save(checkpoint, os.path.join(config.checkpoint_dir, 'best.pth'))
            print(f"  ★ Best model saved! Val Loss: {val_loss:.4f}")
        
        # 每10个epoch或最后一个epoch绘制一次曲线
        if (epoch + 1) % 10 == 0 or epoch == config.num_epochs - 1:
            # 保存训练历史数据
            np.save(os.path.join(config.vis_dir, 'training_history.npy'), hist)
            print(f"✓ 训练历史数据已保存到: {os.path.join(config.vis_dir, 'training_history.npy')}")
    
    print("\n" + "="*60)
    print("Training completed!")
    print("="*60)
    
    # 训练结束后绘制最终的训练曲线
    print("\n" + "="*50)
    print("生成最终训练曲线...")
    print("="*50)
    plot_training_curves(hist, save_dir=config.vis_dir)
    
    # 保存最终训练历史数据
    np.save(os.path.join(config.vis_dir, 'training_history_final.npy'), hist)
    print(f"✓ 最终训练历史数据已保存到: {os.path.join(config.vis_dir, 'training_history_final.npy')}")

if __name__ == '__main__':
    main()