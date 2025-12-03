import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import os
from PIL import Image
from models import ResNetAutoencoder

def test(model, test_loader, device, save_dir):
    """测试函数"""
    model.eval()
    os.makedirs(save_dir, exist_ok=True)
    
    with torch.no_grad():
        for idx, (images, filenames) in enumerate(tqdm(test_loader)):
            images = images.to(device)
            
            # 前向传播
            outputs = model(images)
            
            # 获取语义分割结果
            label_pred = torch.argmax(outputs[0], dim=1).cpu().numpy()
            
            # 保存结果
            for i, filename in enumerate(filenames):
                pred_img = label_pred[i].astype(np.uint8)
                # 调整大小到原始分辨率
                pred_img = Image.fromarray(pred_img).resize((2048, 1024))
                pred_img.save(os.path.join(save_dir, filename))
    
    print(f"Test results saved to {save_dir}")

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    model = ResNetAutoencoder().to(device)
    checkpoint = torch.load('checkpoint.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # 测试
    # test(model, test_loader, device, './test_results')