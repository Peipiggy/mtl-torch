'''
tensorboard日志记录和可视化
'''
import torch
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
import io
from PIL import Image

class SummaryHandler:
    """
    处理训练过程中的可视化和日志记录
    使用TensorBoard进行可视化
    """
    def __init__(self, log_dir, config):
        self.writer = SummaryWriter(log_dir)
        self.config = config
        self.global_step = 0
    
    def log_scalars(self, scalar_dict, step=None):
        """记录标量值"""
        step = step if step is not None else self.global_step
        for key, value in scalar_dict.items():
            if isinstance(value, torch.Tensor):
                value = value.item()
            self.writer.add_scalar(key, value, step)
    
    def log_images(self, images, targets, outputs, step=None):
        """
        记录图像
        
        Args:
            images: [B, 3, H, W] 输入图像
            targets: [label, instance, disparity]
            outputs: [label_logits, instance_pred, disparity_pred]
        """
        step = step if step is not None else self.global_step
        
        # 输入图像
        img_grid = make_grid(images[:4], normalize=True, nrow=2)
        self.writer.add_image('Input/images', img_grid, step)
        
        # 语义分割
        if self.config.use_label_type:
            self._log_segmentation(targets[0], outputs[0], step)
        
        # 实例分割
        if self.config.use_label_inst:
            self._log_instance(targets[1], outputs[1], step)
        
        # 深度估计
        if self.config.use_label_disp:
            self._log_disparity(targets[2], outputs[2], step)
    
    def _log_segmentation(self, label_gt, label_pred, step):
        """记录语义分割结果"""
        # 真值
        label_gt_vis = self._colorize_labels(label_gt[:4])
        self.writer.add_image('Segmentation/ground_truth', label_gt_vis, step)
        
        # 预测
        pred_labels = torch.argmax(label_pred[:4], dim=1)
        label_pred_vis = self._colorize_labels(pred_labels)
        self.writer.add_image('Segmentation/prediction', label_pred_vis, step)
    
    def _log_instance(self, instance_gt, instance_pred, step):
        """记录实例分割结果(中心点回归热图)"""
        # Y方向偏移
        y_gt = instance_gt[:4, 0:1, :, :]
        y_pred = instance_pred[:4, 0:1, :, :]
        
        y_gt_heatmap = self._create_heatmap(y_gt)
        y_pred_heatmap = self._create_heatmap(y_pred)
        
        self.writer.add_image('Instance/y_offset_gt', y_gt_heatmap, step)
        self.writer.add_image('Instance/y_offset_pred', y_pred_heatmap, step)
        
        # X方向偏移
        x_gt = instance_gt[:4, 1:2, :, :]
        x_pred = instance_pred[:4, 1:2, :, :]
        
        x_gt_heatmap = self._create_heatmap(x_gt)
        x_pred_heatmap = self._create_heatmap(x_pred)
        
        self.writer.add_image('Instance/x_offset_gt', x_gt_heatmap, step)
        self.writer.add_image('Instance/x_offset_pred', x_pred_heatmap, step)
        
        # Mask
        mask = instance_gt[:4, 2:3, :, :]
        mask_grid = make_grid(mask, normalize=True, nrow=2)
        self.writer.add_image('Instance/mask', mask_grid, step)
    
    def _log_disparity(self, disp_gt, disp_pred, step):
        """记录深度估计结果"""
        disp_gt_val = disp_gt[:4, 0:1, :, :]
        disp_pred_val = disp_pred[:4, :, :, :]
        
        disp_gt_grid = make_grid(disp_gt_val, normalize=True, nrow=2)
        disp_pred_grid = make_grid(disp_pred_val, normalize=True, nrow=2)
        
        self.writer.add_image('Disparity/ground_truth', disp_gt_grid, step)
        self.writer.add_image('Disparity/prediction', disp_pred_grid, step)
    
    def _colorize_labels(self, labels):
        """
        将标签ID转换为彩色图像
        
        Args:
            labels: [B, H, W] 标签ID
        
        Returns:
            colored: [3, H_grid, W_grid] RGB图像网格
        """
        from config import colors, working_dataset
        
        B, H, W = labels.shape
        colored_images = []
        
        for i in range(B):
            label_img = labels[i].cpu().numpy()
            colored = np.zeros((H, W, 3), dtype=np.uint8)
            
            for label_id, color in enumerate(colors[working_dataset]):
                mask = (label_img == label_id)
                colored[mask] = color
            
            colored_images.append(torch.from_numpy(colored).permute(2, 0, 1))
        
        colored_batch = torch.stack(colored_images)
        grid = make_grid(colored_batch, nrow=2)
        
        return grid
    
    def _create_heatmap(self, tensor):
        """
        创建热图
        
        Args:
            tensor: [B, 1, H, W]
        
        Returns:
            heatmap_grid: [3, H_grid, W_grid]
        """
        B = tensor.shape[0]
        heatmaps = []
        
        for i in range(B):
            data = tensor[i, 0].cpu().numpy()
            
            # 使用matplotlib创建热图
            fig, ax = plt.subplots(figsize=(6, 3))
            im = ax.imshow(data, cmap='jet')
            plt.colorbar(im, ax=ax)
            ax.axis('off')
            
            # 转换为图像
            buf = io.BytesIO()
            plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
            buf.seek(0)
            img = Image.open(buf)
            img_array = np.array(img)[:, :, :3]  # RGB
            plt.close(fig)
            
            heatmaps.append(torch.from_numpy(img_array).permute(2, 0, 1))
        
        heatmap_batch = torch.stack(heatmaps)
        grid = make_grid(heatmap_batch, nrow=2)
        
        return grid
    
    def log_uncertainties(self, multi_loss, step=None):
        """记录不确定性参数"""
        step = step if step is not None else self.global_step
        
        uncertainties = multi_loss.get_uncertainties()
        weights = multi_loss.get_weights()
        
        for i, (sigma_sq, weight) in enumerate(zip(uncertainties, weights)):
            self.writer.add_scalar(f'Uncertainty/sigma_sq_task_{i}', sigma_sq, step)
            self.writer.add_scalar(f'Uncertainty/weight_task_{i}', weight, step)
    
    def log_learning_rate(self, optimizer, step=None):
        """记录学习率"""
        step = step if step is not None else self.global_step
        for i, param_group in enumerate(optimizer.param_groups):
            self.writer.add_scalar(f'LearningRate/group_{i}', 
                                  param_group['lr'], step)
    
    def close(self):
        """关闭writer"""
        self.writer.close()


# 使用示例
"""
summary_handler = SummaryHandler('./logs', config)

# 训练循环中
for step, (images, targets) in enumerate(train_loader):
    outputs = model(images)
    loss, task_losses = loss_handler.get_total_loss(outputs, targets)
    
    # 记录标量
    summary_handler.log_scalars({
        'Loss/total': loss,
        'Loss/segmentation': task_losses[0],
        'Loss/instance': task_losses[1],
        'Loss/disparity': task_losses[2],
    }, step)
    
    # 记录图像
    if step % 100 == 0:
        summary_handler.log_images(images, targets, outputs, step)
    
    # 记录不确定性
    if loss_handler.use_multi_loss:
        summary_handler.log_uncertainties(loss_handler.multi_loss, step)
"""