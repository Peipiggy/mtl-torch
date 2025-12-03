'''
基础卷积操作
'''
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBNReLU(nn.Module):
    """卷积 + BatchNorm + ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class DeconvBNReLU(nn.Module):
    """反卷积 + BatchNorm + ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1):
        super(DeconvBNReLU, self).__init__()
        self.deconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        return self.relu(self.bn(self.deconv(x)))

class DeconvBN(nn.Module):
    """反卷积 + BatchNorm (无ReLU)"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1):
        super(DeconvBN, self).__init__()
        self.deconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bn = nn.BatchNorm2d(out_channels)
    
    def forward(self, x):
        return self.bn(self.deconv(x))

class MaxPoolWithArgmax(nn.Module):
    """带argmax的最大池化"""
    def __init__(self, kernel_size=2, stride=2):
        super(MaxPoolWithArgmax, self).__init__()
        self.pool = nn.MaxPool2d(kernel_size, stride, return_indices=True)
    
    def forward(self, x):
        return self.pool(x)

class MaxUnpool(nn.Module):
    """最大反池化"""
    def __init__(self, kernel_size=2, stride=2):
        super(MaxUnpool, self).__init__()
        self.unpool = nn.MaxUnpool2d(kernel_size, stride)
    
    def forward(self, x, indices):
        return self.unpool(x, indices)

def resize_conv(in_channels, out_channels, scale_factor=2):
    """上采样 + 卷积"""
    return nn.Sequential(
        nn.Upsample(scale_factor=scale_factor, mode='nearest'),
        ConvBNReLU(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
    )