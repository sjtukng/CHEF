import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import numpy as np
from pathlib import Path
from PIL import Image
import pickle
import hashlib
from collections import defaultdict
from tqdm import tqdm
import os
import json
# 在 data_loader.py 开头添加
from datetime import datetime

from config import PathConfig, TransformConfig


class Food101Dataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None):
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        
        # 读取类别列表
        with open(self.data_dir / 'meta' / 'classes.txt', 'r') as f:
            self.classes = [line.strip() for line in f.readlines()]
        
        # 创建类别到索引的映射
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        
        # 读取图像路径和标签
        self.samples = []
        split_file = self.data_dir / 'meta' / f'{split}.txt'
        
        with open(split_file, 'r') as f:
            for line in f:
                img_path = line.strip()
                class_name = img_path.split('/')[0]
                label = self.class_to_idx[class_name]
                full_img_path = self.data_dir / 'images' / f'{img_path}.jpg'
                self.samples.append((full_img_path, label))
        
        print(f"Loaded {len(self.samples)} images from {split} set")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = Image.new('RGB', (224, 224), color=0)
        
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.long)

def get_transforms(split='train'):
    if split == 'train':
        return transforms.Compose([
            transforms.RandomResizedCrop(TransformConfig.IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=TransformConfig.MEAN, std=TransformConfig.STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(TransformConfig.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=TransformConfig.MEAN, std=TransformConfig.STD)
        ])

# def validate_dataset(dataset, name="Dataset"):
#     """验证数据集的基本信息"""
#     print(f"\n[VALIDATION] 验证 {name}:")
#     print(f"  总样本数: {len(dataset)}")
    
#     # 检查前10个样本的标签
#     labels = []
#     for i in range(min(10, len(dataset))):
#         _, label = dataset[i]
#         label_val = label.item() if torch.is_tensor(label) else label
#         labels.append(label_val)
    
#     print(f"  前10个样本标签: {labels}")
#     print(f"  标签类型: {type(labels[0]) if labels else 'N/A'}")
#     print(f"  标签范围: {min(labels) if labels else 'N/A'} - {max(labels) if labels else 'N/A'}")
    
#     return labels


class EfficientTaskGroupDataset:
    """高效任务组数据集 - 只扫描一遍数据集"""
    def __init__(self, dataset, group_indices, group_id, rank=0):
        self.dataset = dataset
        self.group_indices = group_indices
        self.group_id = group_id
        self.rank = rank
        
        if rank == 0:
            print(f"[INFO] 任务组 {group_id} 数据集: {len(self.group_indices)} 个样本")
    
    def __len__(self):
        return len(self.group_indices)
    
    def __getitem__(self, idx):
        original_idx = self.group_indices[idx]
        return self.dataset[original_idx]

class EfficientTaskGroupDataLoader:
    def __init__(self, dataset, task_groups, class_to_idx, batch_size, cache_dir=None, num_workers=4, rank=0, sampler=None, is_validation=False):
        self.task_groups = task_groups
        self.class_to_idx = class_to_idx
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.rank = rank
        
        # 设置缓存目录
        if cache_dir is None:
            cache_dir = PathConfig.CACHE_DIR
        self.cache_dir = Path(cache_dir)
        
        if rank == 0:
            print(f"[INFO] 开始创建高效任务组数据加载器...")
            print(f"[INFO] 任务组数量: {len(task_groups)}")
            print(f"[INFO] 缓存目录: {self.cache_dir}")
        
        # 确保缓存目录存在
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        cache_key = self._generate_stable_cache_key(task_groups)

        self.cache_file = self.cache_dir / f"all_groups_{cache_key}.pkl"
        
        if rank == 0:
            print(f"[INFO] 缓存键: {cache_key}")
            print(f"[INFO] 缓存文件: {self.cache_file}")
            print(f"[INFO] 缓存文件存在: {self.cache_file.exists()}")
        
        # 为每个任务组创建数据子集
        self.task_datasets = {}
        self.task_loaders = {}
        
        # 加载或创建所有任务组的索引
        all_group_indices = self._load_or_create_all_group_indices(dataset, task_groups, cache_key)
        
        successful_groups = 0

        self.sampler = sampler
        self.is_validation = is_validation

        for group_id, class_names in task_groups.items():
            if rank == 0:
                print(f"[INFO] 处理任务组 {group_id}...")
            
            # 检查该任务组是否有样本
            if group_id in all_group_indices and len(all_group_indices[group_id]) > 0:
                # 创建高效的任务组数据集
                efficient_dataset = EfficientTaskGroupDataset(
                    dataset, 
                    all_group_indices[group_id],
                    group_id,
                    rank=rank
                )
                
                self.task_datasets[group_id] = efficient_dataset
                
                # 【关键修改】根据是否有采样器创建数据加载器
                if self.sampler is not None:
                    # 为每个任务组创建特定的采样器
                    group_sampler = torch.utils.data.SubsetRandomSampler(all_group_indices[group_id])
                    if is_validation:
                        # 验证集使用顺序采样
                        group_sampler = torch.utils.data.SequentialSampler(
                            torch.utils.data.Subset(dataset, all_group_indices[group_id])
                        )
                    
                    self.task_loaders[group_id] = DataLoader(
                        efficient_dataset,
                        batch_size=max(4, batch_size),
                        sampler=group_sampler,  # 使用采样器而不是shuffle
                        num_workers=num_workers,
                        pin_memory=True
                    )
                else:
                    self.task_loaders[group_id] = DataLoader(
                        efficient_dataset,
                        batch_size=max(4, batch_size),
                        shuffle=not is_validation,  # 验证集不shuffle
                        num_workers=num_workers,
                        pin_memory=True
                    )

                
                successful_groups += 1
                if rank == 0:
                    print(f"[SUCCESS] 任务组 {group_id}: {len(efficient_dataset)} 个样本")
            else:
                if rank == 0:
                    print(f"[WARNING] 任务组 {group_id} 没有匹配的样本，跳过")
        
        if rank == 0:
            print(f"[SUCCESS] 创建了 {successful_groups} 个任务组数据加载器")
        
        if successful_groups == 0:
            raise ValueError("没有创建任何任务组数据加载器，请检查任务分组配置")
    
    def _generate_stable_cache_key(self, task_groups):
        """生成绝对稳定的缓存键"""
        import hashlib
        import json
        
        # 创建可序列化的任务组表示
        task_groups_data = {}
        for k, v in sorted(task_groups.items()):
            task_groups_data[str(k)] = sorted([str(x) for x in v])
        
        # 创建可序列化的类别映射表示  
        class_to_idx_data = {}
        for k, v in sorted(self.class_to_idx.items()):
            class_to_idx_data[str(k)] = v
        
        # 序列化为JSON字符串
        task_groups_json = json.dumps(task_groups_data, sort_keys=True)
        class_to_idx_json = json.dumps(class_to_idx_data, sort_keys=True)
        
        # 合并并生成MD5
        combined = task_groups_json + class_to_idx_json
        cache_key = hashlib.md5(combined.encode()).hexdigest()[:16]
        
        if self.rank == 0:
            print(f"[INFO] 生成稳定缓存键: {cache_key}")
            print(f"  任务组数量: {len(task_groups)}")
            print(f"  类别数量: {len(self.class_to_idx)}")
        
        return cache_key
    
    def _load_or_create_all_group_indices(self, dataset, task_groups, cache_key):
        """加载或创建所有任务组的索引 - 只扫描一遍数据集"""
        # 检查缓存文件是否存在且有效
        cache_valid = self._is_cache_valid(self.cache_file, dataset, task_groups)
        
        if self.cache_file.exists() and cache_valid:
            if self.rank == 0:
                print(f"[INFO] 从缓存加载所有任务组索引: {self.cache_file}")
            try:
                with open(self.cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                
                # 验证缓存数据的完整性
                if self._validate_cached_data(cached_data, task_groups):
                    if self.rank == 0:
                        print(f"[SUCCESS] 缓存加载成功，包含 {len(cached_data)} 个任务组")
                    return cached_data
                else:
                    if self.rank == 0:
                        print(f"[WARNING] 缓存数据验证失败，重新创建缓存")
            except Exception as e:
                if self.rank == 0:
                    print(f"[WARNING] 加载缓存失败: {e}，重新创建缓存")
        
        # 缓存不存在或无效，创建新的缓存
        if self.rank == 0:
            print(f"[INFO] 创建所有任务组的索引缓存...")
        
        # 构建类别索引到任务组的映射
        class_to_groups = self._build_class_to_groups_mapping(task_groups)
        
        # 一次性扫描数据集，为所有任务组收集索引
        all_group_indices = self._scan_dataset_once(dataset, class_to_groups)
        
        # 只让rank 0保存缓存，避免多进程写入冲突
        if self.rank == 0:
            try:
                # 确保缓存目录存在
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                
                # 保存缓存数据
                with open(self.cache_file, 'wb') as f:
                    pickle.dump(all_group_indices, f)
                
                # 保存缓存元数据
                cache_meta = {
                    'cache_key': cache_key,
                    'timestamp': datetime.now().isoformat(),
                    'dataset_length': len(dataset),
                    'task_groups_count': len(task_groups),
                    'total_samples': sum(len(indices) for indices in all_group_indices.values())
                }
                
                meta_file = self.cache_file.with_suffix('.meta.json')
                with open(meta_file, 'w') as f:
                    json.dump(cache_meta, f, indent=2)
                
                print(f"[SUCCESS] 所有任务组索引缓存已保存: {self.cache_file}")
                print(f"[INFO] 缓存统计: 总匹配样本数: {cache_meta['total_samples']}")
                
            except Exception as e:
                print(f"[ERROR] 保存缓存失败: {e}")
        
        return all_group_indices
    
    def _is_cache_valid(self, cache_file, dataset, task_groups):
        """检查缓存是否有效"""
        if not cache_file.exists():
            return False
        
        # 检查缓存元数据文件
        meta_file = cache_file.with_suffix('.meta.json')
        if not meta_file.exists():
            if self.rank == 0:
                print(f"[WARNING] 缓存元数据文件不存在")
            return False
        
        try:
            with open(meta_file, 'r') as f:
                meta_data = json.load(f)
            
            # 检查数据集长度是否匹配
            if meta_data.get('dataset_length') != len(dataset):
                if self.rank == 0:
                    print(f"[WARNING] 数据集长度不匹配: 缓存={meta_data.get('dataset_length')}, 当前={len(dataset)}")
                return False
            
            # 检查任务组数量是否匹配
            if meta_data.get('task_groups_count') != len(task_groups):
                if self.rank == 0:
                    print(f"[WARNING] 任务组数量不匹配: 缓存={meta_data.get('task_groups_count')}, 当前={len(task_groups)}")
                return False
            
            return True
            
        except Exception as e:
            if self.rank == 0:
                print(f"[WARNING] 读取缓存元数据失败: {e}")
            return False
    
    def _validate_cached_data(self, cached_data, task_groups):
        """验证缓存数据的完整性"""
        if not isinstance(cached_data, dict):
            return False
        
        # 检查所有任务组是否都在缓存中
        for group_id in task_groups.keys():
            if group_id not in cached_data:
                if self.rank == 0:
                    print(f"[WARNING] 任务组 {group_id} 不在缓存中")
                return False
        
        # 检查缓存数据是否非空
        total_samples = sum(len(indices) for indices in cached_data.values())
        if total_samples == 0:
            if self.rank == 0:
                print(f"[WARNING] 缓存数据为空")
            return False
        
        if self.rank == 0:
            print(f"[INFO] 缓存验证通过: {len(cached_data)} 个任务组, {total_samples} 个样本")
        
        return True
    
    def _build_class_to_groups_mapping(self, task_groups):
        """构建类别到任务组的映射"""
        class_to_groups = {}
        missing_classes = []
        
        for group_id, class_names in task_groups.items():
            for class_name in class_names:
                if class_name in self.class_to_idx:
                    class_idx = self.class_to_idx[class_name]
                    if class_idx not in class_to_groups:
                        class_to_groups[class_idx] = []
                    class_to_groups[class_idx].append(group_id)
                else:
                    missing_classes.append(class_name)
        
        if missing_classes and self.rank == 0:
            print(f"[WARNING] 以下类别在数据集中找不到: {missing_classes[:10]}{'...' if len(missing_classes) > 10 else ''}")
        
        if self.rank == 0:
            total_classes = sum(len(classes) for classes in task_groups.values())
            print(f"[INFO] 成功映射 {len(class_to_groups)}/{total_classes} 个类别")
        
        return class_to_groups
    
    def _scan_dataset_once(self, dataset, class_to_groups):
        """只扫描一遍数据集，为所有任务组收集索引"""
        all_group_indices = defaultdict(list)
        total_samples = len(dataset)
        
        if self.rank == 0:
            print(f"[INFO] 开始扫描数据集，共 {total_samples} 个样本...")
            progress_bar = tqdm(total=total_samples, desc="扫描数据集")
        
        matched_samples = 0
        for idx in range(total_samples):
            try:
                _, label = dataset[idx]
                label_idx = label.item() if torch.is_tensor(label) else label
                
                # 检查该样本属于哪些任务组
                if label_idx in class_to_groups:
                    for group_id in class_to_groups[label_idx]:
                        all_group_indices[group_id].append(idx)
                    matched_samples += 1
                
                # 每1000个样本更新一次进度
                if self.rank == 0 and idx > 0 and idx % 1000 == 0:
                    progress_bar.update(1000)
                    progress_bar.set_postfix({
                        '匹配样本': matched_samples,
                        '任务组': len(all_group_indices)
                    })
                    
            except Exception as e:
                if self.rank == 0:
                    print(f"[ERROR] 处理样本 {idx} 时出错: {e}")
                continue
        
        if self.rank == 0:
            progress_bar.close()
            print(f"[INFO] 数据集扫描完成")
            
            # 打印统计信息
            total_matched = sum(len(indices) for indices in all_group_indices.values())
            print(f"[INFO] 总匹配样本数: {total_matched}")
            print(f"[INFO] 各任务组样本分布:")
            for group_id, indices in sorted(all_group_indices.items()):
                print(f"       任务组 {group_id}: {len(indices)} 个样本")
        
        return dict(all_group_indices)
    
    def get_loader(self, group_id):
        return self.task_loaders.get(group_id)
    
    def get_all_loaders(self):
        return self.task_loaders
    
    # def clear_cache(self):
    #     """清除缓存文件（包括元数据）"""
    #     if self.cache_dir.exists():
    #         cache_files = list(self.cache_dir.glob("all_groups_*.pkl"))
    #         meta_files = list(self.cache_dir.glob("all_groups_*.meta.json"))
            
    #         for cache_file in cache_files:
    #             cache_file.unlink()
            
    #         for meta_file in meta_files:
    #             meta_file.unlink()
                
    #         print(f"[INFO] 已清除缓存目录: {self.cache_dir} ({len(cache_files)} 个缓存文件)")
    
    def get_cache_info(self):
        """获取缓存信息"""
        if not self.cache_dir.exists():
            return "缓存目录不存在"
        
        cache_files = list(self.cache_dir.glob("all_groups_*.pkl"))
        if not cache_files:
            return "没有缓存文件"
        
        info = f"缓存目录: {self.cache_dir}\n"
        info += f"缓存文件数量: {len(cache_files)}\n"
        
        for cache_file in cache_files:
            meta_file = cache_file.with_suffix('.meta.json')
            if meta_file.exists():
                try:
                    with open(meta_file, 'r') as f:
                        meta_data = json.load(f)
                    info += f"\n缓存文件: {cache_file.name}\n"
                    info += f"  创建时间: {meta_data.get('timestamp', '未知')}\n"
                    info += f"  数据集长度: {meta_data.get('dataset_length', '未知')}\n"
                    info += f"  任务组数量: {meta_data.get('task_groups_count', '未知')}\n"
                    info += f"  总样本数: {meta_data.get('total_samples', '未知')}\n"
                except Exception as e:
                    info += f"\n缓存文件: {cache_file.name} (元数据读取失败: {e})\n"
            else:
                info += f"\n缓存文件: {cache_file.name} (无元数据)\n"
        
        return info