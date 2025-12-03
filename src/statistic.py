'''
评估指标计算和可视化
'''
import torch
import numpy as np
from sklearn.metrics import average_precision_score
import matplotlib.pyplot as plt
import os

class Statistic:
    """统计和评估类"""
    def __init__(self):
        self.statistics = {
            'total_loss': {'val': [], 'train': []},
            'label_acc': {'val': [], 'train': []},
            'instance_rms': {'val': [], 'train': []},
            'disp_rms': {'val': [], 'train': []},
            'uncertainties': []
        }
    
    def calc_label_accuracy(self, pred, gt, ignore_index=255):
        """计算语义分割准确率"""
        pred_labels = torch.argmax(pred, dim=1)
        gt_labels = torch.argmax(gt, dim=1)
        valid_mask = (gt != ignore_index)
        correct = (pred_labels == gt_labels) & valid_mask
        accuracy = correct.sum().float() / valid_mask.sum().float()
        return accuracy.item()
        # pred_labels = torch.argmax(pred, dim=1)
        # gt_labels = torch.argmax(gt, dim=1)
        # correct = (pred_labels == gt_labels).float().sum()
        # total = gt_labels.numel()
        # return (correct / total).item()
    
    def calc_instance_rms(self, pred, gt, mask):
        """计算实例分割RMS误差"""
        mask = mask.unsqueeze(1)
        valid_pixels = mask.sum()
        if valid_pixels == 0:
            return 0.0
        
        diff = (pred * mask - gt * mask) ** 2
        rms = torch.sqrt(diff.sum() / valid_pixels)
        return rms.item()
    
    def calc_disparity_rms(self, pred, gt, mask):
        """计算深度估计RMS误差"""
        valid_pixels = mask.sum()
        if valid_pixels == 0:
            return 0.0
        
        diff = (pred * mask - gt * mask) ** 2
        rms = torch.sqrt(diff.sum() / valid_pixels)
        return rms.item()

    @staticmethod
    def calc_semantic_iou(pred, target, num_classes, ignore_index=255):
        """
        计算IoU (Intersection over Union)
        
        Args:
            pred: [B, C, H, W] 预测logits
            target: [B, H, W] 真值标签
            num_classes: 类别数
        
        Returns:
            mean_iou: 平均IoU
            class_iou: 各类别IoU
        """
        pred_labels = torch.argmax(pred, dim=1)
        
        ious = []
        for cls in range(num_classes):
            if cls == ignore_index:
                continue
            
            pred_mask = (pred_labels == cls)
            target_mask = (target == cls)
            
            intersection = (pred_mask & target_mask).sum().float()
            union = (pred_mask | target_mask).sum().float()
            
            if union > 0:
                iou = intersection / union
                ious.append(iou.item())
            else:
                ious.append(float('nan'))
        
        class_iou = np.array(ious)
        mean_iou = np.nanmean(class_iou)
        
        return mean_iou, class_iou

    def evaluate(self, model, dataloader, device):
        """评估模型"""
        model.eval()
        total_acc = 0
        total_instance_rms = 0
        total_disp_rms = 0
        
        with torch.no_grad():
            for images, targets in dataloader:
                images = images.to(device)
                targets = [t.to(device) for t in targets]
                
                outputs = model(images)
                
                # 计算指标
                total_acc += self.calc_label_accuracy(outputs[0], targets[0])
                total_instance_rms += self.calc_instance_rms(
                    outputs[1], targets[1][:, :2], targets[1][:, 2])
                total_disp_rms += self.calc_disparity_rms(
                    outputs[2], targets[2][:, 0:1], targets[2][:, 1:2])
        
        n = len(dataloader)
        return {
            'label_acc': total_acc / n,
            'instance_rms': total_instance_rms / n,
            'disp_rms': total_disp_rms / n
        }
    