'''
数据预处理与转换
'''
import os
import numpy as np
import cv2
from tqdm import tqdm
import argparse
from multiprocessing import Pool, cpu_count
import json
import time

class DataPreprocessor:
    """数据预处理器"""
    def __init__(self, config):
        self.config = config
        self.output_size = (config.output_width, config.output_height)  # 注意PIL的顺序是(W,H)
    
    def regress_centers(self, instance_image):
        """计算实例分割的中心点回归标签"""
        instance_image = np.squeeze(instance_image)
        instances = np.unique(instance_image)
        instances = instances[instances > 1000]
        
        mask = np.zeros_like(instance_image, dtype=np.float32)
        mask[instance_image > 1000] = 1
        
        centroid_regression = np.zeros(
            [instance_image.shape[0], instance_image.shape[1], 3],
            dtype=np.float32
        )
        centroid_regression[:, :, 2] = mask
        
        for instance_id in instances:
            instance_pixels = np.where(instance_image == instance_id)
            y_center = np.mean(instance_pixels[0])
            x_center = np.mean(instance_pixels[1])
            y_offset = instance_pixels[0] - y_center
            x_offset = instance_pixels[1] - x_center
            
            for y, x, dy, dx in zip(instance_pixels[0], instance_pixels[1], 
                                   y_offset, x_offset):
                centroid_regression[y, x, :2] = [dy, dx]
        
        return centroid_regression
    
    @staticmethod
    def process_single_image(args):
        """
        处理单张图像（用于多进程）- 使用OpenCV加速
        这个函数必须是静态的，因为multiprocessing需要pickle
        """
        idx, city_dir, img_file, input_dir, output_dir, set_name, output_size = args
        
        img_id = img_file.split('_leftImg8bit')[0]
        
        try:
            # 1. 处理输入图像 (使用OpenCV)
            input_img_path = os.path.join(input_dir, 'leftImg8bit', set_name, city_dir, img_file)
            input_img = cv2.imread(input_img_path)
            input_img = cv2.resize(input_img, output_size, interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(os.path.join(
                output_dir, f'{set_name}_input', f'{idx:08d}.png'
            ), input_img)
            
            # 2. 处理语义分割标签 (使用OpenCV)
            label_file = f'{img_id}_gtFine_labelIds.png'
            label_path = os.path.join(input_dir, 'gtFine', set_name, city_dir, label_file)
            if os.path.exists(label_path):
                label_img = cv2.imread(label_path, cv2.IMREAD_UNCHANGED)
                label_img = cv2.resize(label_img, output_size, interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(os.path.join(
                    output_dir, f'{set_name}_labels_type', f'{idx:08d}.png'
                ), label_img)
            
            # 3. 处理实例分割标签 (使用OpenCV)
            instance_file = f'{img_id}_gtFine_instanceIds.png'
            instance_path = os.path.join(input_dir, 'gtFine', set_name, city_dir, instance_file)
            if os.path.exists(instance_path):
                instance_img = cv2.imread(instance_path, cv2.IMREAD_UNCHANGED)
                instance_img = cv2.resize(instance_img, output_size, interpolation=cv2.INTER_NEAREST)
                
                # 计算中心点回归（这是最耗时的部分）
                centroid_regression = DataPreprocessor._regress_centers_static(instance_img)
                np.save(os.path.join(
                    output_dir, f'{set_name}_labels_instance', f'{idx:08d}.npy'
                ), centroid_regression.transpose(2, 0, 1))
            
            # 4. 处理视差图 (使用OpenCV)
            disp_file = f'{img_id}_disparity.png'
            disp_path = os.path.join(input_dir, 'disparity', set_name, city_dir, disp_file)
            if os.path.exists(disp_path):
                disp_img = cv2.imread(disp_path, cv2.IMREAD_UNCHANGED)
                disp_img = cv2.resize(disp_img, output_size, interpolation=cv2.INTER_LINEAR)
                cv2.imwrite(os.path.join(
                    output_dir, f'{set_name}_disparity', f'{idx:08d}.png'
                ), disp_img)
                
                mask = (disp_img > 0).astype(np.uint8) * 255
                cv2.imwrite(os.path.join(
                    output_dir, f'{set_name}_disparity_mask', f'{idx:08d}.png'
                ), mask)
            else:
                # 创建空占位符
                dummy_disp = np.zeros((output_size[1], output_size[0]), dtype=np.uint8)
                cv2.imwrite(os.path.join(
                    output_dir, f'{set_name}_disparity', f'{idx:08d}.png'
                ), dummy_disp)
                cv2.imwrite(os.path.join(
                    output_dir, f'{set_name}_disparity_mask', f'{idx:08d}.png'
                ), dummy_disp)
            
            return True, None
        
        except Exception as e:
            return False, f"Error processing {img_file}: {e}"
    
    @staticmethod
    def _regress_centers_static(instance_image):
        """静态版本的regress_centers，用于多进程"""
        instance_image = np.squeeze(instance_image)
        instances = np.unique(instance_image)
        instances = instances[instances > 1000]
        
        mask = np.zeros_like(instance_image, dtype=np.float32)
        mask[instance_image > 1000] = 1
        
        centroid_regression = np.zeros(
            [instance_image.shape[0], instance_image.shape[1], 3],
            dtype=np.float32
        )
        centroid_regression[:, :, 2] = mask
        
        for instance_id in instances:
            instance_pixels = np.where(instance_image == instance_id)
            y_center = np.mean(instance_pixels[0])
            x_center = np.mean(instance_pixels[1])
            y_offset = instance_pixels[0] - y_center
            x_offset = instance_pixels[1] - x_center
            
            for y, x, dy, dx in zip(instance_pixels[0], instance_pixels[1], 
                                   y_offset, x_offset):
                centroid_regression[y, x, :2] = [dy, dx]
        
        return centroid_regression
    
    def process_image_set(self, input_dir, output_dir, set_name='train', num_workers=None):
        """
        处理一个数据集（多进程版本）
        
        Args:
            input_dir: 输入目录
            output_dir: 输出目录
            set_name: 'train', 'val', 或 'test'
            num_workers: 并行进程数，默认为CPU核心数
        """
        print(f"Processing {set_name} set...")
        
        # 创建输出目录
        dirs_to_create = [
            f'{set_name}_input',
            f'{set_name}_labels_type',
            f'{set_name}_labels_instance',
            f'{set_name}_disparity',
            f'{set_name}_disparity_mask'
        ]
        
        for dir_name in dirs_to_create:
            os.makedirs(os.path.join(output_dir, dir_name), exist_ok=True)
        
        # 获取所有图像文件
        image_files = []
        leftimg_dir = os.path.join(input_dir, 'leftImg8bit', set_name)
        
        if not os.path.exists(leftimg_dir):
            print(f"Warning: Directory not found: {leftimg_dir}")
            return
        
        for city_dir in sorted(os.listdir(leftimg_dir)):
            city_path = os.path.join(leftimg_dir, city_dir)
            if os.path.isdir(city_path):
                for f in sorted(os.listdir(city_path)):
                    if f.endswith('_leftImg8bit.png'):
                        image_files.append((city_dir, f))
        
        if len(image_files) == 0:
            print(f"Warning: No images found in {leftimg_dir}")
            return
        
        print(f"Found {len(image_files)} images")
        
        # 准备多进程参数
        if num_workers is None:
            num_workers = max(1, cpu_count() - 1)  # 留一个核心给系统
        
        print(f"Using {num_workers} worker processes")
        
        # 准备所有任务参数
        tasks = [
            (idx, city_dir, img_file, input_dir, output_dir, set_name, self.output_size)
            for idx, (city_dir, img_file) in enumerate(image_files)
        ]
        
        # 使用进程池并行处理
        success_count = 0
        error_count = 0
        start_time = time.time()
        
        with Pool(processes=num_workers) as pool:
            # 使用imap_unordered可以更快地获取结果，添加详细的进度信息
            results = list(tqdm(
                pool.imap_unordered(DataPreprocessor.process_single_image, tasks, chunksize=2),
                total=len(tasks),
                desc=f"Processing {set_name}",
                unit="img",
                ncols=100,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
            ))
            
            for success, error_msg in results:
                if success:
                    success_count += 1
                else:
                    error_count += 1
                    if error_msg:
                        print(f"\n{error_msg}")
        
        elapsed_time = time.time() - start_time
        print(f"\nFinished processing {set_name} set:")
        print(f"  Success: {success_count} images")
        print(f"  Errors: {error_count} images")
        print(f"  Time: {elapsed_time:.2f}s ({elapsed_time/60:.2f}min)")
        print(f"  Speed: {success_count/elapsed_time:.2f} img/s")


def main():
    parser = argparse.ArgumentParser(description='Preprocess data for MTL (Multi-process version)')
    parser.add_argument('--input_dir', type=str, required=True,
                       help='Input directory (e.g., CityScapes root)')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory')
    parser.add_argument('--output_height', type=int, default=256)
    parser.add_argument('--output_width', type=int, default=512)
    parser.add_argument('--sets', nargs='+', default=['train', 'val'],
                       help='Which sets to process')
    parser.add_argument('--num_workers', type=int, default=None,
                       help='Number of parallel workers (default: CPU count - 1)')
    
    args = parser.parse_args()
    
    # 创建配置
    from utils.utils import Config
    config = Config()
    config.output_height = args.output_height
    config.output_width = args.output_width
    preprocessor = DataPreprocessor(config)
    
    # 处理每个数据集
    for set_name in args.sets:
        preprocessor.process_image_set(
            args.input_dir, 
            args.output_dir, 
            set_name,
            num_workers=args.num_workers
        )
    
    print("All done!")


if __name__ == '__main__':
    main()