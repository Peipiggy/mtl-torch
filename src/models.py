'''
编码器-解码器架构
'''
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet101

from convnet import ConvBNReLU, MaxPoolWithArgmax, MaxUnpool, DeconvBNReLU

# 以下是VGG风格的编码器和解码器，但没有在模型中使用
class Encoder(nn.Module):
    """VGG风格的编码器"""
    def __init__(self, use_argmax_pooling=True):
        super(Encoder, self).__init__()
        self.use_argmax_pooling = use_argmax_pooling
        
        # Pool1
        self.conv1_1 = ConvBNReLU(3, 64)
        self.conv1_2 = ConvBNReLU(64, 64)
        self.pool1 = MaxPoolWithArgmax() if use_argmax_pooling else nn.MaxPool2d(2, 2)
        
        # Pool2
        self.conv2_1 = ConvBNReLU(64, 128)
        self.conv2_2 = ConvBNReLU(128, 128)
        self.pool2 = MaxPoolWithArgmax() if use_argmax_pooling else nn.MaxPool2d(2, 2)
        
        # Pool3
        self.conv3_1 = ConvBNReLU(128, 256)
        self.conv3_2 = ConvBNReLU(256, 256)
        self.conv3_3 = ConvBNReLU(256, 256)
        self.pool3 = MaxPoolWithArgmax() if use_argmax_pooling else nn.MaxPool2d(2, 2)
        
        # Pool4
        self.conv4_1 = ConvBNReLU(256, 512)
        self.conv4_2 = ConvBNReLU(512, 512)
        self.conv4_3 = ConvBNReLU(512, 512)
        self.pool4 = MaxPoolWithArgmax() if use_argmax_pooling else nn.MaxPool2d(2, 2)
        
        # Pool5
        self.conv5_1 = ConvBNReLU(512, 512)
        self.conv5_2 = ConvBNReLU(512, 512)
        self.conv5_3 = ConvBNReLU(512, 512)
        self.pool5 = MaxPoolWithArgmax() if use_argmax_pooling else nn.MaxPool2d(2, 2)
    
    def forward(self, x):
        indices = []
        
        # Encoder
        x = self.conv1_2(self.conv1_1(x))
        if self.use_argmax_pooling:
            x, idx1 = self.pool1(x)
            indices.append(idx1)
        else:
            x = self.pool1(x)
        
        x = self.conv2_2(self.conv2_1(x))
        if self.use_argmax_pooling:
            x, idx2 = self.pool2(x)
            indices.append(idx2)
        else:
            x = self.pool2(x)
        
        x = self.conv3_3(self.conv3_2(self.conv3_1(x)))
        if self.use_argmax_pooling:
            x, idx3 = self.pool3(x)
            indices.append(idx3)
        else:
            x = self.pool3(x)
        
        x = self.conv4_3(self.conv4_2(self.conv4_1(x)))
        if self.use_argmax_pooling:
            x, idx4 = self.pool4(x)
            indices.append(idx4)
        else:
            x = self.pool4(x)
        
        x = self.conv5_3(self.conv5_2(self.conv5_1(x)))
        if self.use_argmax_pooling:
            x, idx5 = self.pool5(x)
            indices.append(idx5)
        else:
            x = self.pool5(x)
        
        return x, indices if self.use_argmax_pooling else x

class Decoder(nn.Module):
    """解码器"""
    def __init__(self, num_classes, use_argmax_pooling=True):
        super(Decoder, self).__init__()
        self.use_argmax_pooling = use_argmax_pooling
        
        # Unpool1
        self.unpool1 = MaxUnpool() if use_argmax_pooling else nn.Upsample(scale_factor=2, mode='nearest')
        self.deconv5_3 = DeconvBNReLU(512, 512, stride=1, output_padding=0)
        self.deconv5_2 = DeconvBNReLU(512, 512, stride=1, output_padding=0)
        self.deconv5_1 = DeconvBNReLU(512, 512, stride=1, output_padding=0)
        
        # Unpool2
        self.unpool2 = MaxUnpool() if use_argmax_pooling else nn.Upsample(scale_factor=2, mode='nearest')
        self.deconv4_3 = DeconvBNReLU(512, 512, stride=1, output_padding=0)
        self.deconv4_2 = DeconvBNReLU(512, 512, stride=1, output_padding=0)
        self.deconv4_1 = DeconvBNReLU(512, 256, stride=1, output_padding=0)
        
        # Unpool3
        self.unpool3 = MaxUnpool() if use_argmax_pooling else nn.Upsample(scale_factor=2, mode='nearest')
        self.deconv3_3 = DeconvBNReLU(256, 256, stride=1, output_padding=0)
        self.deconv3_2 = DeconvBNReLU(256, 256, stride=1, output_padding=0)
        self.deconv3_1 = DeconvBNReLU(256, 128, stride=1, output_padding=0)
        
        # Unpool4
        self.unpool4 = MaxUnpool() if use_argmax_pooling else nn.Upsample(scale_factor=2, mode='nearest')
        self.deconv2_2 = DeconvBNReLU(128, 128, stride=1, output_padding=0)
        self.deconv2_1 = DeconvBNReLU(128, 64, stride=1, output_padding=0)
        
        # Unpool5
        self.unpool5 = MaxUnpool() if use_argmax_pooling else nn.Upsample(scale_factor=2, mode='nearest')
        self.deconv1_2 = DeconvBNReLU(64, 64, stride=1, output_padding=0)
        self.deconv1_1 = DeconvBNReLU(64, num_classes, stride=1, output_padding=0)
    
    def forward(self, x, indices=None):
        if self.use_argmax_pooling and indices is not None:
            x = self.unpool1(x, indices[4])
        else:
            x = self.unpool1(x)
        x = self.deconv5_1(self.deconv5_2(self.deconv5_3(x)))
        
        if self.use_argmax_pooling and indices is not None:
            x = self.unpool2(x, indices[3])
        else:
            x = self.unpool2(x)
        x = self.deconv4_1(self.deconv4_2(self.deconv4_3(x)))
        
        if self.use_argmax_pooling and indices is not None:
            x = self.unpool3(x, indices[2])
        else:
            x = self.unpool3(x)
        x = self.deconv3_1(self.deconv3_2(self.deconv3_3(x)))
        
        if self.use_argmax_pooling and indices is not None:
            x = self.unpool4(x, indices[1])
        else:
            x = self.unpool4(x)
        x = self.deconv2_1(self.deconv2_2(x))
        
        if self.use_argmax_pooling and indices is not None:
            x = self.unpool5(x, indices[0])
        else:
            x = self.unpool5(x)
        x = self.deconv1_1(self.deconv1_2(x))
        
        return x

class ResNetEncoder(nn.Module):
    """ResNet101编码器"""
    def __init__(self, output_stride=8):
        super(ResNetEncoder, self).__init__()
        resnet = resnet101(pretrained=True)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
    
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

class ResNetDecoder(nn.Module):
    """ResNet解码器 - 修复版本"""
    def __init__(self, num_classes, activation=True):
        super(ResNetDecoder, self).__init__()
        # 先降维，再上采样
        self.conv0 = nn.Conv2d(2048, 512, 3, padding=1)
        self.bn0 = nn.BatchNorm2d(512)
        self.relu0 = nn.ReLU(inplace=True)
        
        self.conv1 = nn.Conv2d(512, 256, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(256)
        self.relu1 = nn.ReLU(inplace=True)
        
        # 最后输出层
        self.conv2 = nn.Conv2d(256, num_classes, 1)
        self.activation = activation
        if activation:
            self.relu2 = nn.ReLU(inplace=True)
    
    def forward(self, x):
        # x: [B, 2048, H/32, W/32]
        x = self.relu0(self.bn0(self.conv0(x)))  # [B, 512, H/32, W/32]
        x = self.relu1(self.bn1(self.conv1(x)))  # [B, 256, H/32, W/32]
        x = self.conv2(x)                        # [B, num_classes, H/32, W/32]
        
        if self.activation:
            x = self.relu2(x)
        
        # 最后上采样到原图尺寸（此时通道数已经很小）
        x = F.interpolate(x, scale_factor=32, mode='bilinear', align_corners=False)
        
        return x

class ResNetAutoencoder(nn.Module):
    """基于ResNet的多任务学习模型 - 修复版本"""
    def __init__(self, num_classes_list=[34, 2, 1], num_decoders=3):
        super(ResNetAutoencoder, self).__init__()
        self.encoder = ResNetEncoder()
        self.decoders = nn.ModuleList([
            ResNetDecoder(num_classes_list[i], activation=(i not in [0, 1, 2]))
            for i in range(num_decoders)
        ])
        self.num_decoders = num_decoders
    
    def forward(self, x):
        # 编码
        encoded = self.encoder(x)  # [B, 2048, H/32, W/32]
        
        # 多个解码器（每个解码器内部处理上采样）
        outputs = []
        for decoder in self.decoders:
            outputs.append(decoder(encoded))
        
        return outputs
# class ResNetDecoder(nn.Module):
#     """ResNet解码器"""
#     def __init__(self, num_classes, activation=True):
#         super(ResNetDecoder, self).__init__()
#         self.conv0 = nn.Conv2d(2048, 512, 3, padding=1)
#         self.bn0 = nn.BatchNorm2d(512)
#         self.relu0 = nn.ReLU(inplace=True)
        
#         self.conv1 = nn.Conv2d(512, 512, 1)
#         self.bn1 = nn.BatchNorm2d(512)
#         self.relu1 = nn.ReLU(inplace=True)
        
#         self.conv2 = nn.Conv2d(512, num_classes, 1)
#         self.activation = activation
#         if activation:
#             self.relu2 = nn.ReLU(inplace=True)
    
#     def forward(self, x):
#         x = self.relu0(self.bn0(self.conv0(x)))
#         x = self.relu1(self.bn1(self.conv1(x)))
#         x = self.conv2(x)
#         if self.activation:
#             x = self.relu2(x)
#         return x

# class ResNetAutoencoder(nn.Module):
#     """基于ResNet的多任务学习模型"""
#     def __init__(self, num_classes_list=[34, 2, 1], num_decoders=3):
#         super(ResNetAutoencoder, self).__init__()
#         self.encoder = ResNetEncoder()
#         self.decoders = nn.ModuleList([
#             ResNetDecoder(num_classes_list[i], activation=(i not in [0, 1, 2]))
#             for i in range(num_decoders)
#         ])
#         self.num_decoders = num_decoders
    
#     def forward(self, x):
#         # 编码
#         encoded = self.encoder(x)
        
#         # 上采样到目标尺寸
#         encoded = F.interpolate(encoded, size=(x.size(2), x.size(3)), 
#                                mode='bilinear', align_corners=False)
        
#         # 多个解码器
#         outputs = []
#         for decoder in self.decoders:
#             outputs.append(decoder(encoded))
        
#         return outputs