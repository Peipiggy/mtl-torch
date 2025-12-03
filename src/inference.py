import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import os
from tqdm import tqdm
from models import ResNetAutoencoder
def inference(model, dataloader, device, save_dir):
    """推理函数"""
    model.eval()
    os.makedirs(os.path.join(save_dir, 'label'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'instance'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'disp'), exist_ok=True)
    
    with torch.no_grad():
        for idx, (images, _) in enumerate(tqdm(dataloader)):
            images = images.to(device)
            
            # 前向传播
            outputs = model(images)
            
            # 任务1: 语义分割
            label_pred = torch.argmax(outputs[0], dim=1).cpu().numpy()
            
            # 任务2: 实例分割
            instance_pred = outputs[1].cpu().numpy()
            
            # 任务3: 深度估计
            disp_pred = outputs[2].cpu().numpy()
            
            # 保存结果
            for i in range(images.size(0)):
                Image.fromarray(label_pred[i].astype(np.uint8)).save(
                    os.path.join(save_dir, 'label', f'{idx*images.size(0)+i:08d}.png'))
                np.save(os.path.join(save_dir, 'instance', f'{idx*images.size(0)+i:08d}.npy'), 
                       instance_pred[i])
                Image.fromarray(disp_pred[i, 0]).save(
                    os.path.join(save_dir, 'disp', f'{idx*images.size(0)+i:08d}.png'))

def load_checkpoint(model, checkpoint_path):
    """加载检查点"""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ResNetAutoencoder().to(device)
    model = load_checkpoint(model, 'checkpoint.pth')
    
    # inference(model, test_loader, device, './results')