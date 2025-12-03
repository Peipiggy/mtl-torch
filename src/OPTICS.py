'''
OPTICS聚类算法
'''
import numpy as np
from sklearn.cluster import OPTICS as OPTICS_sklearn

class Point:
    """聚类点"""
    def __init__(self, x_dist, y_dist, row, col):
        self.x_dist = x_dist
        self.y_dist = y_dist
        self.row = row
        self.col = col
        self.x_center = -x_dist + col
        self.y_center = -y_dist + row
        self.cd = None
        self.rd = None
        self.processed = False
    
    def distance(self, point):
        return np.sqrt((point.x_center - self.x_center)**2 + 
                      (point.y_center - self.y_center)**2)

def pre_process(x_y_mask):
    """预处理实例分割输出"""
    point_list = []
    y_dist = x_y_mask[:, :, 0]
    x_dist = x_y_mask[:, :, 1]
    mask = x_y_mask[:, :, 2]
    
    for row in range(mask.shape[0]):
        for col in range(mask.shape[1]):
            if mask[row, col] == 0:
                continue
            point_list.append(Point(x_dist[row, col], y_dist[row, col], row, col))
    
    return point_list

def calc_clusters_img(raw_img, min_samples=5, eps=5):
    """使用OPTICS聚类"""
    pts_list = pre_process(raw_img)
    
    if len(pts_list) == 0:
        return np.zeros((raw_img.shape[0], raw_img.shape[1], 3))
    
    # 提取中心坐标
    centers = np.array([[p.x_center, p.y_center] for p in pts_list])
    
    # 使用sklearn的OPTICS
    clustering = OPTICS_sklearn(min_samples=min_samples, max_eps=eps)
    labels = clustering.fit_predict(centers)
    
    # 生成彩色图像
    new_img = np.zeros((raw_img.shape[0], raw_img.shape[1]))
    for pt, label in zip(pts_list, labels):
        if label != -1:  # 忽略噪声点
            new_img[pt.row, pt.col] = label + 1
    
    return to_rgb(new_img)

def to_rgb(bw_im):
    """将实例ID转换为RGB图像"""
    instances = np.unique(bw_im)
    instances = instances[instances != 0]
    
    rgb_im = np.zeros((*bw_im.shape, 3), dtype=np.uint8)
    for instance in instances:
        color = np.random.randint(0, 255, size=3)
        mask = (bw_im == instance)
        rgb_im[mask] = color
    
    return rgb_im