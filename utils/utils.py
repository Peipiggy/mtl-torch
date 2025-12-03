import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt
import datetime

class Utils:
    """通用工具类"""
    
    @staticmethod
    def get_model(model_name='ResNet', num_classes_list=[34, 2, 1], pretrained=True):
        """
        获取模型
        
        Args:
            model_name: 模型名称
            num_classes_list: 各任务的输出类别数
            pretrained: 是否使用预训练权重
        """
        from models import ResNetAutoencoder, SegNetAutoencoder
        
        models = {
            'ResNet': ResNetAutoencoder,
            'SegNet': SegNetAutoencoder,
        }
        
        if model_name not in models:
            raise ValueError(f"Unknown model: {model_name}")
        
        model = models[model_name](
            num_classes_list=num_classes_list,
            num_decoders=len(num_classes_list)
        )
        
        return model
    
    @staticmethod
    def colorize_labels(labels, colors):
        """
        将标签ID转换为RGB图像
        
        Args:
            labels: [H, W] 或 [B, H, W] 标签ID
            colors: list of [R, G, B] 颜色列表
        
        Returns:
            colored: [H, W, 3] 或 [B, H, W, 3] RGB图像
        """
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        
        single_image = (labels.ndim == 2)
        if single_image:
            labels = labels[np.newaxis, ...]
        
        B, H, W = labels.shape
        colored = np.zeros((B, H, W, 3), dtype=np.uint8)
        
        for batch_idx in range(B):
            for label_id, color in enumerate(colors):
                mask = (labels[batch_idx] == label_id)
                colored[batch_idx][mask] = color
        
        if single_image:
            colored = colored[0]
        
        return colored
    
    # @staticmethod
    # def compute_accuracy(pred, target, ignore_index=255):
    #     """
    #     计算像素准确率
        
    #     Args:
    #         pred: [B, C, H, W] 预测logits
    #         target: [B, H, W] 真值标签
    #     """
    #     pred_labels = torch.argmax(pred, dim=1)
        
    #     valid_mask = (target != ignore_index)
    #     correct = (pred_labels == target) & valid_mask
        
    #     accuracy = correct.sum().float() / valid_mask.sum().float()
    #     return accuracy.item()
    
    # @staticmethod
    # def compute_iou(pred, target, num_classes, ignore_index=255):
    #     """
    #     计算IoU (Intersection over Union)
        
    #     Args:
    #         pred: [B, C, H, W] 预测logits
    #         target: [B, H, W] 真值标签
    #         num_classes: 类别数
        
    #     Returns:
    #         mean_iou: 平均IoU
    #         class_iou: 各类别IoU
    #     """
    #     pred_labels = torch.argmax(pred, dim=1)
        
    #     ious = []
    #     for cls in range(num_classes):
    #         if cls == ignore_index:
    #             continue
            
    #         pred_mask = (pred_labels == cls)
    #         target_mask = (target == cls)
            
    #         intersection = (pred_mask & target_mask).sum().float()
    #         union = (pred_mask | target_mask).sum().float()
            
    #         if union > 0:
    #             iou = intersection / union
    #             ious.append(iou.item())
    #         else:
    #             ious.append(float('nan'))
        
    #     class_iou = np.array(ious)
    #     mean_iou = np.nanmean(class_iou)
        
    #     return mean_iou, class_iou
    
    @staticmethod
    def save_checkpoint(model, optimizer, epoch, loss, filepath):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
        }
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    @staticmethod
    def load_checkpoint(model, optimizer, filepath):
        """加载检查点"""
        if not os.path.exists(filepath):
            print(f"Checkpoint not found: {filepath}")
            return 0, float('inf')
        
        checkpoint = torch.load(filepath)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        epoch = checkpoint['epoch']
        loss = checkpoint['loss']
        
        print(f"Checkpoint loaded from {filepath} (epoch {epoch})")
        return epoch, loss
    
    @staticmethod
    def visualize_predictions(image, targets, outputs, colors, save_path=None):
        """
        可视化预测结果
        
        Args:
            image: [3, H, W] 输入图像
            targets: [label, instance, disparity]
            outputs: [label_logits, instance_pred, disparity_pred]
            colors: 颜色列表
            save_path: 保存路径
        """
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        
        # 输入图像
        img_np = image.cpu().numpy().transpose(1, 2, 0)
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())
        axes[0, 0].imshow(img_np)
        axes[0, 0].set_title('Input Image')
        axes[0, 0].axis('off')
        
        # 语义分割
        label_gt = targets[0].cpu().numpy()
        label_pred = torch.argmax(outputs[0], dim=0).cpu().numpy()
        
        label_gt_colored = Utils.colorize_labels(label_gt, colors)
        label_pred_colored = Utils.colorize_labels(label_pred, colors)
        
        axes[0, 1].imshow(label_gt_colored)
        axes[0, 1].set_title('Segmentation GT')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(label_pred_colored)
        axes[0, 2].set_title('Segmentation Pred')
        axes[0, 2].axis('off')
        
        # 实例分割 (Y偏移)
        y_gt = targets[1][0].cpu().numpy()
        y_pred = outputs[1][0].cpu().numpy()
        
        im1 = axes[1, 1].imshow(y_gt, cmap='jet')
        axes[1, 1].set_title('Instance Y-offset GT')
        axes[1, 1].axis('off')
        plt.colorbar(im1, ax=axes[1, 1])
        
        im2 = axes[1, 2].imshow(y_pred, cmap='jet')
        axes[1, 2].set_title('Instance Y-offset Pred')
        axes[1, 2].axis('off')
        plt.colorbar(im2, ax=axes[1, 2])
        
        # 深度估计
        disp_gt = targets[2][0].cpu().numpy()
        disp_pred = outputs[2][0].cpu().numpy()
        
        im3 = axes[2, 1].imshow(disp_gt, cmap='plasma')
        axes[2, 1].set_title('Disparity GT')
        axes[2, 1].axis('off')
        plt.colorbar(im3, ax=axes[2, 1])
        
        im4 = axes[2, 2].imshow(disp_pred, cmap='plasma')
        axes[2, 2].set_title('Disparity Pred')
        axes[2, 2].axis('off')
        plt.colorbar(im4, ax=axes[2, 2])
        
        # 隐藏多余的子图
        axes[1, 0].axis('off')
        axes[2, 0].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


def create_timestamped_dir(base_dir, prefix="train"):
    """
    创建带时间戳的文件夹，用于管理实验/模型版本
    
    Args:
        base_dir (str): 母目录路径，由用户自定义
        prefix (str): 文件夹前缀，建议使用有意义的名称
    
    Returns:
        str: 创建的完整路径
    """
    # 生成时间戳：YYYYMMDD_HHMMSS
    timestamp = datetime.now().strftime("%Y%m%d")
    
    # 创建完整路径
    full_path = os.path.join(base_dir, f"{prefix}_{timestamp}")
    
    # 创建目录
    os.makedirs(full_path, exist_ok=True)
    
    return full_path

# 配置类
class Config:
    """训练配置"""
    def __init__(self):
        # 数据路径
        self.data_root = '/home/zoupenglang/models/mtl_torch/processed_data'
        
        # 数据尺寸
        self.input_height = 1024
        self.input_width = 2048
        self.output_height = 1024
        self.output_width = 2048
        self.need_resize = False  # 注意：数据已经是1024x2048了，不需要resize
        self.max_disp_pix = 32257.0
        
        # 训练参数
        self.batch_size = 8  # 注意：1024x2048很大，建议从小batch开始
        self.learning_rate = 2e-5 # 建议从标准学习率开始
        self.num_epochs = 500
        self.num_workers = 8  # 建议减少，避免内存问题
        
        # 任务配置
        self.use_label_type = True
        self.use_label_inst = True
        self.use_label_disp = True
        self.use_multi_loss = True
        
        # 预处理
        self.input_pre_process = 'resNet_pre'  # ResNet风格预处理: [-1, 1]
        
        # 检查点和日志
        self.train_dir = create_timestamped_dir("/home/zoupenglang/models/mtl_torch/results/train", prefix="train")
        self.checkpoint_dir = os.path.join(self.train_dir, "checkpoint")
        self.log_dir = os.path.join(self.train_dir, "log")
        self.vis_dir = create_timestamped_dir("/home/zoupenglang/models/mtl_torch/results/vis", prefix="vis")
        self.save_interval = 10  # 每5个epoch保存一次
        self.log_interval = 10
        
        # 其他
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'



# 使用示例
"""
# 创建配置
config = Config()

# 获取模型
model = Utils.get_model('ResNet', num_classes_list=[34, 2, 1])

# 计算准确率
accuracy = Utils.compute_accuracy(pred, target)

# 计算IoU
mean_iou, class_iou = Utils.compute_iou(pred, target, num_classes=34)

# 保存检查点
Utils.save_checkpoint(model, optimizer, epoch, loss, 'checkpoint.pth')

# 加载检查点
epoch, loss = Utils.load_checkpoint(model, optimizer, 'checkpoint.pth')

# 可视化
Utils.visualize_predictions(image, targets, outputs, colors, 'result.png')
"""