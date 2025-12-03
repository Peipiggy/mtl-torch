'''
实现多任务uncertainty损失函数
'''
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskUncertaintyLoss(nn.Module):
    """
    多任务不确定性损失
    论文: "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics"
    
    Loss = Σ(1/(2σ²_i) * L_i + log(σ_i))
    """
    def __init__(self, num_tasks=3):
        super(MultiTaskUncertaintyLoss, self).__init__()
        # 初始化可学习的log(σ²)参数
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
        # # 直接学习σ²参数，初始化为uniform(0.2, 1.0)
        # init_values = torch.rand(num_tasks) * 0.8 + 0.2  # uniform(0.2, 1.0)
        # self.sigmas_sq = nn.Parameter(init_values)
    
    def forward(self, losses):
        """
        Args:
            losses: list of task losses [loss1, loss2, loss3]
        Returns:
            weighted total loss
        """
        total_loss = 0

        # 学习log(σ²)参数时
        for i, loss in enumerate(losses):
            # 使用log(σ²)来保证数值稳定性
            precision = torch.exp(-self.log_vars[i])
            total_loss += precision * loss + self.log_vars[i]   # 使用log(σ²)来保证数值稳定性
        # # 直接学习σ²参数时
        # for i, loss in enumerate(losses):
        #     factor = 1.0/ (2.0 * self.sigmas_sq[i])
        #     total_loss += factor * loss + torch.log(self.sigmas_sq[i])
        return total_loss

    def get_uncertainties(self):
        """返回当前的不确定性值 σ²"""
        return torch.exp(self.log_vars).detach().cpu().numpy()
    
    def get_weights(self):
        """返回当前的任务权重 1/(2σ²)"""
        return (torch.exp(-self.log_vars) / 2).detach().cpu().numpy()

# class MultiTaskUncertaintyLoss(nn.Module):
#     """
#     多任务不确定性损失
#     论文: "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics"
    
#     数学公式:
#     L_total = Σ_i [ 1/(2σ²_i) * L_i + log(σ_i) ]
#            = Σ_i [ exp(-log_σ²_i) * L_i + 0.5 * log_σ²_i ]
    
#     其中:
#     - L_i: 第i个任务的损失
#     - σ²_i: 第i个任务的不确定性(可学习参数)
#     - log_σ²_i: 为了数值稳定性，实际学习log(σ²)
    
#     直觉理解:
#     - σ²大 → 任务不确定性高 → 权重小
#     - σ²小 → 任务确定性高 → 权重大
#     """
#     def __init__(self, num_tasks=3, init_log_vars=None):
#         super(MultiTaskUncertaintyLoss, self).__init__()
        
#         # 初始化log(σ²)参数
#         if init_log_vars is None:
#             # 默认初始化为0，对应σ²=1
#             init_log_vars = torch.zeros(num_tasks)
        
#         # 可学习的不确定性参数
#         self.log_vars = nn.Parameter(init_log_vars)
#         self.num_tasks = num_tasks
    
#     def forward(self, task_losses):
#         """
#         Args:
#             task_losses: list of scalar losses [loss_1, loss_2, ..., loss_n]
        
#         Returns:
#             total_loss: 加权后的总损失
#         """
#         total_loss = 0
        
#         for i, loss in enumerate(task_losses):
#             # 计算精度 precision = 1/(2σ²) = exp(-log_σ²) / 2
#             precision = torch.exp(-self.log_vars[i])
            
#             # 加权损失 + 正则项
#             total_loss += precision * loss + self.log_vars[i]
        
#         return total_loss
    
#     def get_uncertainties(self):
#         """返回当前的不确定性值 σ²"""
#         return torch.exp(self.log_vars).detach().cpu().numpy()
    
#     def get_weights(self):
#         """返回当前的任务权重 1/(2σ²)"""
#         return (torch.exp(-self.log_vars) / 2).detach().cpu().numpy()


class MTLLossHandler:
    """多任务损失处理器"""
    def __init__(self, config):
        self.config = config
        self.use_multi_loss = config.use_multi_loss
        
        # 初始化多任务不确定性损失
        if self.use_multi_loss:
            self.multi_loss = MultiTaskUncertaintyLoss(num_tasks=3)
        else:
            self.multi_loss = None
    
    def compute_losses(self, outputs, targets):
        """
        计算各任务的损失
        
        Args:
            outputs: [label_logits, instance_output, disparity_output]
            targets: [label_gt, instance_gt, disparity_gt]
        
        Returns:
            task_losses: list of individual task losses
        """
        task_losses = []
        
        # 任务1: 语义分割 - 交叉熵损失
        if self.config.use_label_type:
            label_loss = self.compute_label_loss(outputs[0], targets[0])
            task_losses.append(label_loss)
        
        # 任务2: 实例分割 - L1 masked loss
        if self.config.use_label_inst:
            instance_loss = self.compute_instance_loss(outputs[1], targets[1])
            task_losses.append(instance_loss)
        
        # 任务3: 深度估计 - L1 masked loss
        if self.config.use_label_disp:
            disparity_loss = self.compute_disparity_loss(outputs[2], targets[2])
            task_losses.append(disparity_loss)
        
        return task_losses
    
    def compute_label_loss(self, logits, labels):
        """
        语义分割损失 (交叉熵)
        
        Args:
            logits: [B, num_classes, H, W]
            labels: [B, H, W] 或 [B, num_classes, H, W] (one-hot)
        """
        if labels.dim() == 4:  # one-hot格式
            labels = torch.argmax(labels, dim=1)
        
        loss = F.cross_entropy(logits, labels, ignore_index=255)
        return loss
    
    def compute_instance_loss(self, pred, target):
        """
        实例分割损失 (中心点回归的L1损失)
        
        Args:
            pred: [B, 2, H, W] 预测的(y, x)偏移
            target: [B, 3, H, W] 真值[y_offset, x_offset, mask]
        """
        # # 提取偏移量和mask
        # xy_gt = target[:, :2, :, :]  # [B, 2, H, W]
        # mask = target[:, 2:3, :, :]  # [B, 1, H, W]
        # mask = mask.repeat(1, 2, 1, 1)  # [B, 2, H, W]
        
        # # 只在有效区域计算损失
        # pred_masked = pred * mask
        # gt_masked = xy_gt * mask
        
        # # L1损失
        # diff = torch.abs(pred_masked - gt_masked)
        # num_valid = mask.sum() + 1e-6
        # loss = diff.sum() / num_valid

        mask = target[:, 2:3, :, :]
        mask_2ch = mask.repeat(1, 2, 1, 1)
        pred_masked = pred * mask_2ch
        gt_masked = target[:, :2, :, :] * mask_2ch

        num_valid = mask.sum() + 1e-6
        loss = F.l1_loss(pred_masked, gt_masked, reduction='sum') / num_valid
        
        return loss
    
    def compute_disparity_loss(self, pred, target):
        """
        深度估计损失 (L1损失)
        
        Args:
            pred: [B, 1, H, W] 预测的视差
            target: [B, 2, H, W] [disparity, mask]
        """
        disp_mask = target[:, 1:2, :, :]
        # 只在有效区域内计算
        disp_pred = pred * disp_mask
        disp_gt = target[:, 0:1, :, :] * disp_mask
        
        # L1损失
        num_valid = disp_mask.sum() + 1e-6
        loss = F.l1_loss(disp_pred, disp_gt, reduction='sum') / num_valid
        
        return loss
    
    def get_total_loss(self, outputs, targets):
        """
        计算总损失
        
        Returns:
            total_loss: 总损失
            task_losses: 各任务损失列表
        """
        task_losses = self.compute_losses(outputs, targets)
        
        if self.use_multi_loss and self.multi_loss is not None:
            # 使用不确定性加权
            total_loss = self.multi_loss(task_losses)
        else:
            # 简单求和
            total_loss = sum(task_losses)
        
        return total_loss, task_losses


# 使用示例
"""
config = Config()
loss_handler = MTLLossHandler(config)

# 训练循环中
outputs = model(images)
total_loss, task_losses = loss_handler.get_total_loss(outputs, targets)

# 如果使用不确定性加权
if loss_handler.use_multi_loss:
    uncertainties = loss_handler.multi_loss.get_uncertainties()
    print(f"Uncertainties: {uncertainties}")
"""