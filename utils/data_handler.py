'''
数据加载器
'''
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
import os
from scipy import io as scipy_io

class MTLDataset(Dataset):
    """
    多任务学习数据集
    加载三个任务的数据:
    1. 语义分割标签 (labelID)
    2. 实例分割标签 (instanceID - 中心点回归)
    3. 深度/视差图 (disparity)
    """
    def __init__(self, root_dir, set_name='train', transform=None, config=None):
        """
        Args:
            root_dir: 数据根目录
            set_name: 'train', 'val', 或 'test'
            transform: 数据增强
            config: 配置对象
        """
        self.root_dir = root_dir
        self.set_name = set_name
        self.transform = transform
        self.config = config
        
        # 设置路径
        self.input_dir = os.path.join(root_dir, f'{set_name}_input')
        self.label_type_dir = os.path.join(root_dir, f'{set_name}_labels_type')
        self.label_instance_dir = os.path.join(root_dir, f'{set_name}_labels_instance')
        self.disparity_dir = os.path.join(root_dir, f'{set_name}_disparity')
        self.disparity_mask_dir = os.path.join(root_dir, f'{set_name}_disparity_mask')
        
        # 获取所有图像文件
        self.image_files = sorted([f for f in os.listdir(self.input_dir) if f.endswith('.png')])
        
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        """
        返回:
            image: [3, H, W] RGB图像
            targets: list of [label, instance, disparity]
                - label: [H, W] 语义分割标签
                - instance: [3, H, W] [y_offset, x_offset, mask]
                - disparity: [2, H, W] [disp_value, mask]
        """
        img_name = self.image_files[idx]
        img_id = img_name.split('.')[0]
        
        # 加载输入图像
        image = Image.open(os.path.join(self.input_dir, img_name)).convert('RGB')
        image = np.array(image, dtype=np.float32)
        
        # 加载语义分割标签
        label = Image.open(os.path.join(self.label_type_dir, img_name))
        label = np.array(label, dtype=np.uint8)
        
        # 加载实例分割标签 (中心点回归)
        instance_path = os.path.join(self.label_instance_dir, f'{img_id}.npy')
        yx_mask = np.load(instance_path)  # [3, H, W]: [y_offset, x_offset, mask]
        
        # 如果需要resize，调整偏移量
        if self.config and self.config.need_resize:
            h_scale = self.config.output_height / self.config.input_height
            w_scale = self.config.output_width / self.config.input_width
            yx_mask[0] = yx_mask[0] * h_scale
            yx_mask[1] = yx_mask[1] * w_scale
        
        # 加载视差图
        disp_img = Image.open(os.path.join(self.disparity_dir, img_name))
        disp_img = np.array(disp_img, dtype=np.float32)
        disp_img = disp_img / self.config.max_disp_pix if self.config else disp_img / 32257.0
        
        # 加载视差mask
        disp_mask = Image.open(os.path.join(self.disparity_mask_dir, img_name))
        disp_mask = np.array(disp_mask, dtype=np.float32)
        
        # 组合视差和mask
        disparity = np.stack([disp_img, disp_mask], axis=0)  # [2, H, W]
        
        # 数据增强
        if self.transform:
            image, label, yx_mask, disparity = self.transform(image, label, yx_mask, disparity)
        
        # 转换为Tensor
        image = torch.from_numpy(image).permute(2, 0, 1)  # [H, W, 3] -> [3, H, W]
        label = torch.from_numpy(label).long()
        instance = torch.from_numpy(yx_mask).float()
        disparity = torch.from_numpy(disparity).float()
        
        # 图像预处理 (ResNet风格: [-1, 1])
        if self.config and self.config.input_pre_process == 'resNet_pre':
            image = (image / 255.0 - 0.5) * 2.0
        else:
            image = image / 255.0
        
        return image, [label, instance, disparity]


def get_dataloader(root_dir, set_name='train', batch_size=4, shuffle=True, 
                   num_workers=4, config=None):
    """创建数据加载器"""
    dataset = MTLDataset(root_dir, set_name, config=config)
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )
    return dataloader


class DataTransform:
    """数据增强类"""
    def __init__(self, output_size=(256, 512), augment=True):
        self.output_size = output_size
        self.augment = augment
    
    def __call__(self, image, label, instance, disparity):
        # Resize
        from torchvision import transforms
        import torch.nn.functional as F
        
        # 这里可以添加更多数据增强
        # 如随机裁剪、翻转、颜色抖动等
        
        return image, label, instance, disparity