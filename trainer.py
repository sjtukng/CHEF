import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data.distributed import DistributedSampler
import time
import json
import csv
import time
import os
import pickle
import fcntl  # 用于文件锁
import gc
from datetime import datetime, timedelta
import numpy as np
from tqdm import tqdm

from config import TrainingConfig, PathConfig, PhaseConfig
from data_loader import EfficientTaskGroupDataLoader
from utils import compute_loss, reduce_tensor, gather_scalar_metrics, save_checkpoint, log_metrics


class Trainer:
    def __init__(self, rank, world_size, model, train_dataset, val_dataset, 
                 task_group_file=None, save_dir="./checkpoints"):
        self.rank = rank
        self.world_size = world_size
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.task_group_file = task_group_file
        self.save_dir = save_dir
        
        # 【11月18日修改】创建数据加载器
        self._create_data_loaders()
        # 【关键】创建验证集任务组加载器
        self.val_task_group_loader = None
        if TrainingConfig.USE_MOE and self.task_group_file:
            self.val_task_group_loader = self._create_val_task_group_loader()
            if self.rank == 0:
                if self.val_task_group_loader:
                    print(f"[INFO] 验证集任务组加载器创建成功")
                else:
                    print(f"[WARNING] 验证集任务组加载器创建失败")

        # 检查GPU环境
        self._check_gpu_environment()
        
        # 初始化DDP
        self._init_ddp()
        
        # 创建数据加载器
        self._create_data_loaders()
        
        # 初始化优化器和调度器
        self._init_optimizer()
        
        # 训练历史记录
        self.history = self._init_history()
        self.best_val_acc = 0.0
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)

    
    def _check_gpu_environment(self):
        """检查GPU环境配置"""
        print(f"[INFO] 进程 {self.rank} GPU检查:")
        print(f"  CUDA可用: {torch.cuda.is_available()}")
        print(f"  CUDA设备数量: {torch.cuda.device_count()}")
        print(f"  当前设备: {torch.cuda.current_device()}")
        
        if self.rank < torch.cuda.device_count():
            print(f"  设备名称: {torch.cuda.get_device_name(self.rank)}")
        else:
            print(f"  设备名称: N/A")
        
        if 'CUDA_VISIBLE_DEVICES' in os.environ:
            print(f"  CUDA_VISIBLE_DEVICES: {os.environ['CUDA_VISIBLE_DEVICES']}")
        else:
            print(f"  CUDA_VISIBLE_DEVICES: 未设置")
        
        # 验证GPU分配
        if self.rank >= torch.cuda.device_count():
            raise ValueError(f"进程 {self.rank} 请求的GPU设备不存在，可用设备: {torch.cuda.device_count()}")
    
    def _init_ddp(self):
        """初始化分布式训练"""
        # 首先设置当前GPU设备
        torch.cuda.set_device(self.rank)
        
        # 初始化进程组
        try:
            dist.init_process_group(
                backend='nccl',
                init_method='tcp://127.0.0.1:28765',
                rank=self.rank, 
                world_size=self.world_size,
                timeout=timedelta(seconds=50)
            )
            print(f"[INFO] 进程 {self.rank} 成功初始化DDP，使用GPU: {self.rank}")
        except Exception as e:
            print(f"[ERROR] 进程 {self.rank} 初始化DDP失败: {e}")
            raise
        
        # 将模型移动到当前GPU
        self.model = self.model.to(self.rank)
        
        # 使用DDP包装模型 - 在专家专业化阶段需要设置 find_unused_parameters=True
        try:
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model, 
                device_ids=[self.rank],
                output_device=self.rank,
                find_unused_parameters=True,  # 关键修复：允许未使用的参数
                gradient_as_bucket_view=True,  # 使用bucket view优化
                static_graph=False  # 如果是静态计算图
            )
            print(f"[INFO] 进程 {self.rank} 成功包装DDP模型")
        except Exception as e:
            print(f"[ERROR] 进程 {self.rank} 包装DDP模型失败: {e}")
            raise
    
    def _create_data_loaders(self):
        # 训练数据加载器
        self.train_sampler = DistributedSampler(
            self.train_dataset, 
            num_replicas=self.world_size, 
            rank=self.rank, 
            shuffle=True
        )
        
        bs = TrainingConfig.BATCH_SIZE // self.world_size
        self.train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=bs,
            num_workers=TrainingConfig.NUM_WORKERS,
            pin_memory=TrainingConfig.PIN_MEMORY,
            sampler=self.train_sampler,
            shuffle=False
        )
        
        # 验证数据加载器
        self.val_sampler = DistributedSampler(
            self.val_dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=False
        )
        
        self.val_loader = torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=bs,
            num_workers=TrainingConfig.NUM_WORKERS,
            pin_memory=TrainingConfig.PIN_MEMORY,
            sampler=self.val_sampler,
            shuffle=False
        )
        
        # 任务组数据加载器 - 只在启用MoE时创建
        self.task_group_loader = None
        if TrainingConfig.USE_MOE and self.task_group_file:
            self.task_group_loader = self._create_task_group_loader()
            if self.rank == 0:
                print(f"[INFO] MoE已启用，创建任务组数据加载器")
        else:
            if self.rank == 0:
                print(f"[INFO] MoE未启用，使用标准数据加载器")
    
    def _create_task_group_loader(self):
        """创建任务组数据加载器"""
        try:
            with open(self.task_group_file, 'rb') as f:
                task_groups_data = pickle.load(f)
            
            if self.rank == 0:
                print(f"[INFO] 任务组文件加载成功，数据类型: {type(task_groups_data)}")
            
            # 统一处理不同的数据结构
            task_groups = None
            if isinstance(task_groups_data, dict):
                task_groups = task_groups_data
            elif isinstance(task_groups_data, (list, tuple)):
                task_groups = {i: group for i, group in enumerate(task_groups_data)}
            else:
                if self.rank == 0:
                    print(f"[ERROR] 不支持的任务组数据格式: {type(task_groups_data)}")
                return None
            
            if task_groups:
                # 使用数据集的class_to_idx
                class_to_idx = getattr(self.train_dataset, 'class_to_idx', {})
                
                # 设置缓存目录
                cache_dir = os.path.join(self.save_dir, "task_group_cache") if TrainingConfig.USE_CACHE else None
                
                # 清除缓存（如果需要）
                if TrainingConfig.CLEAR_CACHE and cache_dir and self.rank == 0:
                    import shutil
                    if os.path.exists(cache_dir):
                        shutil.rmtree(cache_dir)
                        print(f"[INFO] 已清除缓存目录: {cache_dir}")
                
                return EfficientTaskGroupDataLoader(
                    self.train_dataset,
                    task_groups,
                    class_to_idx,
                    batch_size=max(4, TrainingConfig.BATCH_SIZE // self.world_size),
                    cache_dir=cache_dir,
                    num_workers=TrainingConfig.NUM_WORKERS,
                    rank=self.rank
                )
        except Exception as e:
            if self.rank == 0:
                print(f"[ERROR] 创建任务组数据加载器失败: {e}")
                import traceback
                traceback.print_exc()
        
        return None
    
    def _init_optimizer(self):
        """初始化优化器和学习率调度器"""
        # 分离不同部分的参数
        visual_encoder_params = []
        text_encoder_params = []
        moe_params = []
        other_params = []

        for name, param in self.model.named_parameters():
            if 'image_encoder' in name or 'resnet_blocks' in name:
                visual_encoder_params.append(param)
            elif 'text_encoder' in name or 'clip_model' in name:
                text_encoder_params.append(param)
            elif 'moe' in name:
                moe_params.append(param)
            else:
                other_params.append(param)

        # 创建优化器
        self.optimizer = optim.Adam([
            {'params': visual_encoder_params, 'lr': TrainingConfig.LEARNING_RATE * 0.1},
            {'params': text_encoder_params, 'lr': TrainingConfig.LEARNING_RATE * 0.1},
            {'params': moe_params, 'lr': TrainingConfig.LEARNING_RATE},
            {'params': other_params, 'lr': TrainingConfig.LEARNING_RATE}
        ])

        self.scheduler = StepLR(self.optimizer, step_size=20, gamma=0.1)
    
    def _init_history(self):
        """初始化训练历史记录"""
        return {
            'train_loss': [], 'train_lce_raw_loss': [], 'train_reg_loss': [], 'train_entropy_loss': [],
            'train_balance_loss': [], 'train_acc': [], 'train_routing_acc': [],  # 【新增】路由准确率
            'val_loss': [], 'val_lce_raw_loss': [], 'val_reg_loss': [], 
            'val_entropy_loss': [], 'val_balance_loss': [],
            'val_acc': [], 'epoch_times': [],
            'training_phases': [],
            # 【2025-11-18新增】专家专业化阶段详细指标
            'expert_only_group_metrics': []
        }
    
    def train_with_task_groups(self, global_epoch, num_epochs, phase_name):
        """【2025-11-18重大修改】专家专业化训练：每个任务组只训练对应专家"""
        
        # 进程同步
        if self.world_size > 1:
            dist.barrier()
        
        self.model.train()
        
        # 初始化统计
        total_loss = 0.0
        total_lce_raw_loss = 0.0
        total_reg_loss = 0.0
        total_entropy_loss = 0.0
        total_balance_loss = 0.0
        total_correct = 0.0
        total_samples = 0.0
        total_batches = 0
        
        # 获取所有任务组加载器
        task_loaders = self.task_group_loader.get_all_loaders()
        
        if self.rank == 0:
            print(f"[INFO] 【专家专业化阶段】开始，共有 {len(task_loaders)} 个任务组")
        
        # 【2025-11-18新增】记录每个任务组的详细指标
        group_metrics = {}
        
        # 为每个任务组训练
        for group_id, loader in task_loaders.items():
            # 【2025-12-24关键修改】只激活当前任务组对应的专家
            # 确保 group_id 是字符串格式，与映射表匹配
            if isinstance(group_id, str) and not group_id.startswith('group_'):
                # 确保 group_id 有正确的格式
                self.model.module.set_expert_activation(f'group_{group_id}')
            else:
                self.model.module.set_expert_activation(group_id)
            
            # 任务组局部统计
            group_loss = 0.0
            group_lce_raw_loss = 0.0
            group_reg_loss = 0.0
            group_entropy_loss = 0.0
            group_balance_loss = 0.0
            group_correct = 0.0
            group_samples = 0
            group_batches = 0
            
            if self.rank == 0:
                group_bar = tqdm(loader, desc=f'Phase {phase_name} | Group {group_id} | Epoch {global_epoch+1}/{num_epochs}')
            else:
                group_bar = loader
            
            
            for batch_idx, (images, labels) in enumerate(group_bar):
        
                images, labels = images.to(self.rank), labels.to(self.rank)
                # 将原始标签映射为任务组的索引
         
                # 前向传播 - 只使用当前激活的专家
                outputs = self.model(images)
                # 计算损失
                loss, lce_raw_loss, reg_loss, reg_components = compute_loss(
                    self.rank, outputs, labels, TrainingConfig.LAMBDA
                )
                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                # 准确率计算
                _, predicted = torch.max(outputs['logits_raw'].data, 1)
                correct = (predicted == labels).sum().item()
                
                # 累加统计
                total_loss += loss.item()
                total_lce_raw_loss += lce_raw_loss.item()
                total_reg_loss += reg_loss.item()
                total_entropy_loss += reg_components.get('entropy_loss', 0)
                total_balance_loss += reg_components.get('balance_loss', 0)
                total_correct += correct
                total_samples += labels.size(0)
                total_batches += 1
                
                # 任务组统计
                group_loss += loss.item()
                group_lce_raw_loss += lce_raw_loss.item()
                group_reg_loss += reg_loss.item()
                group_entropy_loss += reg_components.get('entropy_loss', 0)
                group_balance_loss += reg_components.get('balance_loss', 0)
                group_correct += correct
                group_samples += labels.size(0)
                group_batches += 1

                if self.rank == 0:
                    current_acc = 100 * group_correct / group_samples if group_samples > 0 else 0
                    current_loss = group_loss / group_batches if group_batches > 0 else 0
                    group_bar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                        'group': group_id,
                        'acc': f'{current_acc:.2f}%',
                        'avg_loss': f'{current_loss:.4f}',
                        'reg_loss': f'{reg_loss.item():.4f}'
                    })
           

            # 计算当前任务组的指标
            if group_batches > 0:
                group_avg_loss = group_loss / group_batches
                group_avg_acc = 100 * group_correct / group_samples if group_samples > 0 else 0
                
                group_metrics[group_id] = {
                    'loss': group_avg_loss,
                    'accuracy': group_avg_acc,
                    'samples': group_samples,
                    'batches': group_batches
                }
                
                if self.rank == 0:
                    print(f"[INFO] 任务组 {group_id} 完成: 准确率 {group_avg_acc:.2f}%, 损失 {group_avg_loss:.4f}")
            

        # 【2025-11-18新增】保存任务组详细指标
        if self.rank == 0 and group_metrics:
            self.history['expert_only_group_metrics'].append({
                'epoch': global_epoch,
                'group_metrics': group_metrics,
                'timestamp': datetime.now().isoformat()
            })
            
            # 打印每个任务组的详细指标
            print(f"\n[专家专业化阶段] Epoch {global_epoch+1} 任务组详细指标:")
            for group_id, metrics in group_metrics.items():
                print(f"  任务组 {group_id}: 准确率 {metrics['accuracy']:.2f}%, 损失 {metrics['loss']:.4f}, 样本数 {metrics['samples']}")
        
        # 分布式聚合总指标
        total_metrics = {
            'loss': total_loss,
            'lce_raw': total_lce_raw_loss,
            'reg': total_reg_loss,
            'entropy': total_entropy_loss,
            'balance': total_balance_loss,
            'correct': total_correct,
            'samples': total_samples,                                          
            'batches': total_batches
        }
        
        synced_total_metrics = {}
        for key, value in total_metrics.items():
            value_tensor = torch.tensor(value, device=self.rank)
            dist.all_reduce(value_tensor, op=dist.ReduceOp.SUM)
            synced_total_metrics[key] = value_tensor.item() / self.world_size
        
        # 计算全局平均指标
        num_batches = synced_total_metrics['batches'] if synced_total_metrics['batches'] > 0 else 1
        global_avg_loss = synced_total_metrics['loss'] / num_batches
        global_avg_acc = 100 * synced_total_metrics['correct'] / synced_total_metrics['samples'] if synced_total_metrics['samples'] > 0 else 0
        
        # 返回完整的训练指标
        train_metrics = {
            'train_loss': global_avg_loss,
            'train_lce_raw_loss': synced_total_metrics['lce_raw'] / num_batches,
            'train_reg_loss': synced_total_metrics['reg'] / num_batches,
            'train_entropy_loss': synced_total_metrics['entropy'] / num_batches,
            'train_balance_loss': synced_total_metrics['balance'] / num_batches,
            'train_acc': global_avg_acc,
            'train_routing_acc': 0.0  # 【新增】专家专业化阶段没有路由准确率
        }
        
        if self.rank == 0:
            print(f"[INFO] 专家专业化阶段完成 (全局平均):")
            print(f"  平均损失: {global_avg_loss:.4f}")
            print(f"  平均准确率: {global_avg_acc:.2f}%")
            print(f"  正则损失: {train_metrics['train_reg_loss']:.4f}")
        
        return global_avg_loss, train_metrics

    def validate_with_task_groups(self, global_epoch, num_epochs, phase_name):
        """【修复】专家专业化验证 - 使用标准验证方法避免数据重复"""
        
        if self.rank == 0:
            print(f"[INFO] 专家专业化验证: 使用标准验证方法避免数据重复")
        
        # 激活所有专家进行智能路由
        self.model.module.set_expert_activation(None)
        
        # 【关键修复】直接使用标准的分布式验证加载器
        return self.validate(global_epoch, num_epochs, phase_name)

    def train_with_full_data(self, global_epoch, num_epochs, phase_name):

        torch.cuda.empty_cache()
        gc.collect()
        if self.rank == 0:
            print("使用完整数据进行训练")
            memory_allocated = torch.cuda.memory_allocated(0) / 1e9
            memory_reserved = torch.cuda.memory_reserved(0) / 1e9
            print(f"[内存监控] 训练前: 已分配 {memory_allocated:.2f}GB, 保留 {memory_reserved:.2f}GB")
   
        self.model.train()
   
        train_loss = 0.0
        train_lce_raw_loss = 0.0
        train_reg_loss = 0.0
        train_entropy_loss = 0.0
        train_balance_loss = 0.0
        correct = 0
        total = 0
        
        if self.rank == 0:
            train_bar = tqdm(self.train_loader, desc=f'Phase {phase_name} | Epoch {global_epoch+1}/{num_epochs} [Train]')
        else:
            train_bar = self.train_loader

        for batch_idx, (images, labels) in enumerate(train_bar):

            # 【新增】批次前内存检查
            if batch_idx % 10 == 0 and self.rank == 0:
                torch.cuda.synchronize()
                memory_allocated = torch.cuda.memory_allocated(0) / 1e9
                print(f"[内存监控] Batch {batch_idx}: 已分配 {memory_allocated:.2f}GB")
                
                # 如果内存过高，清理缓存
                if memory_allocated > 10.0:  # 10GB阈值
                    print(f"[内存警告] 内存使用过高，清理缓存...")
                    torch.cuda.empty_cache()

            images, labels = images.to(self.rank), labels.to(self.rank)     
            outputs = self.model(images)            
            
            loss, lce_raw_loss, reg_loss, reg_components = compute_loss(
                self.rank, outputs, labels, TrainingConfig.LAMBDA
            )

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        
            train_loss += loss.item()
            train_lce_raw_loss += lce_raw_loss.item()
            train_reg_loss += reg_loss.item()
            train_entropy_loss += reg_components.get('entropy_loss', 0)
            train_balance_loss += reg_components.get('balance_loss', 0)
            
            _, predicted = torch.max(outputs['logits_raw'].data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            if self.rank == 0:
                train_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100 * correct / total:.2f}%'
                })
        
        # 计算本地指标
        num_batches = len(self.train_loader)
        local_metrics = {
            'train_loss': train_loss / num_batches,
            'train_lce_raw_loss': train_lce_raw_loss / num_batches,
            'train_reg_loss': train_reg_loss / num_batches,
            'train_entropy_loss': train_entropy_loss / num_batches,
            'train_balance_loss': train_balance_loss / num_batches,
            'train_acc': 100 * correct / total if total > 0 else 0
        }
        
        # 【新增】分布式聚合所有指标
        global_metrics = {}
        for key, value in local_metrics.items():
            value_tensor = torch.tensor(value, device=self.rank)
            dist.all_reduce(value_tensor, op=dist.ReduceOp.SUM)
            global_metrics[key] = value_tensor.item() / self.world_size
        
        # 返回统一的训练指标结构
        train_metrics = {
            'train_loss': global_metrics['train_loss'],
            'train_lce_raw_loss': global_metrics['train_lce_raw_loss'],
            'train_reg_loss': global_metrics['train_reg_loss'],
            'train_entropy_loss': global_metrics['train_entropy_loss'],
            'train_balance_loss': global_metrics['train_balance_loss'],
            'train_acc': global_metrics['train_acc'],
            'train_routing_acc': 0.0  # 【新增】完整数据训练阶段没有路由准确率
        }
        
        if self.rank == 0:
            print(f"[INFO] 完整数据训练完成 (全局平均): 准确率 {global_metrics['train_acc']:.2f}%")
        
        return global_metrics['train_loss'], train_metrics

    def _get_expert_id_for_group(self, group_id):
        """获取任务组对应的专家ID"""
        # 尝试不同的键格式
        if isinstance(group_id, str) and group_id.startswith('group_'):
            try:
                return int(group_id.replace('group_', ''))
            except ValueError:
                pass
        
        # 如果是数字，直接返回
        if isinstance(group_id, (int, np.integer)):
            return group_id
        
        # 尝试从映射中获取
        if hasattr(self.model.module, 'task_group_to_expert'):
            mapping = self.model.module.task_group_to_expert
            if group_id in mapping:
                return mapping[group_id]
            elif str(group_id) in mapping:
                return mapping[str(group_id)]
        
        # 默认映射
        try:
            return int(str(group_id).replace('group_', ''))
        except:
            return 0

    def _create_soft_targets(self, group_id, expert_id, batch_size):
        """
        创建软目标，考虑任务组之间的相似性
        """
        device = torch.device(f'cuda:{self.rank}')
        
        # 基础目标：主要专家
        soft_targets = torch.zeros(batch_size, self.model.module.num_experts, device=device)
        soft_targets[:, expert_id] = 0.8
        
        # 添加相似任务组的权重（简单实现）
        # 在实际应用中，可以根据任务组嵌入的相似度计算
        num_experts = self.model.module.num_experts
        for i in range(num_experts):
            if i != expert_id:
                # 随机分配小权重给其他专家
                soft_targets[:, i] = 0.2 / (num_experts - 1)
        
        # 归一化
        soft_targets = F.normalize(soft_targets, p=1, dim=1)
        
        return soft_targets

        def train_enhanced_gate_network(self, global_epoch, num_epochs, phase_name):
            """
            增强版门网络训练
            """
            self.model.train()
            
            # 设置门网络训练模式
            self.model.module.set_training_mode("gate_only")
            
            total_loss = 0.0
            total_routing_correct = 0
            total_samples = 0
            total_batches = 0
            
            task_loaders = self.task_group_loader.get_all_loaders()
            
            if self.rank == 0:
                print(f"[INFO] 【增强门网络训练阶段】开始，共有 {len(task_loaders)} 个任务组")
            
            # 为每个任务组训练
            for group_id, loader in task_loaders.items():
                expert_id = self._get_expert_id_for_group(group_id)
                if expert_id is None:
                    continue
                
                if self.rank == 0:
                    group_bar = tqdm(loader, desc=f'Enhanced Gate | Group {group_id} -> Expert {expert_id}')
                else:
                    group_bar = loader
                
                for batch_idx, (images, labels) in enumerate(group_bar):
                    images, labels = images.to(self.rank), labels.to(self.rank)
                    
                    # 前向传播
                    outputs = self.model(images)
                    gate_weights = outputs.get('moe_gating_weights', None)
                    
                    if gate_weights is None:
                        print(f"[WARNING] 未获取到门权重，跳过批次")
                        continue
                    
                    # 【关键】门网络训练目标
                    batch_size = images.size(0)
                    
                    # 方法1：硬目标（one-hot）
                    hard_targets = torch.full((batch_size,), expert_id, 
                                            dtype=torch.long, device=self.rank)
                    
                    # 方法2：软目标（考虑相似任务组）
                    soft_targets = self._create_soft_targets(group_id, expert_id, batch_size)
                    
                    # 组合损失
                    hard_loss = F.cross_entropy(gate_weights, hard_targets)
                    soft_loss = F.kl_div(F.log_softmax(gate_weights, dim=1), soft_targets)
                    
                    # 动态调整硬/软损失权重
                    epoch_progress = global_epoch / num_epochs
                    hard_weight = max(0.5, 1.0 - epoch_progress * 0.5)  # 从1.0逐渐降到0.5
                    soft_weight = 1.0 - hard_weight
                    
                    routing_loss = hard_weight * hard_loss + soft_weight * soft_loss
                    
                    # 反向传播
                    self.optimizer.zero_grad()
                    routing_loss.backward()
                    
                    # 梯度裁剪（防止梯度爆炸）
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
                    
                    self.optimizer.step()
                    
                    # 统计
                    with torch.no_grad():
                        _, predicted = torch.max(gate_weights, 1)
                        correct = (predicted == hard_targets).sum().item()
                        
                        total_loss += routing_loss.item()
                        total_routing_correct += correct
                        total_samples += batch_size
                        total_batches += 1
                    
                    # 进度更新
                    if self.rank == 0 and batch_idx % 10 == 0:
                        current_acc = 100 * total_routing_correct / total_samples if total_samples > 0 else 0
                        group_bar.set_postfix({
                            'loss': f'{routing_loss.item():.4f}',
                            'acc': f'{current_acc:.2f}%',
                            'hard_w': f'{hard_weight:.2f}'
                        })
            
            # 计算指标
            avg_loss = total_loss / total_batches if total_batches > 0 else 0
            avg_routing_acc = 100 * total_routing_correct / total_samples if total_samples > 0 else 0
        
            # 返回训练指标
            train_metrics = {
                'train_loss': avg_loss,
                'train_routing_acc': avg_routing_acc,
                'train_lce_raw_loss': 0.0,
                'train_reg_loss': 0.0,
                'train_entropy_loss': 0.0,
                'train_balance_loss': 0.0,
                'train_acc': 0.0
            }
            
            if self.rank == 0:
                print(f"\n[增强门网络训练] Epoch {global_epoch+1}")
                print(f"  路由准确率: {avg_routing_acc:.2f}%")
                print(f"  平均损失: {avg_loss:.4f}")
            
            return avg_loss, train_metrics

    # 在 【20206年1月7日增加】
    def train_gate_only_with_task_groups(self, global_epoch, num_epochs, phase_name):
        """【新增】门网络专用训练：让门网络学会选择正确的专家"""
        torch.cuda.empty_cache()
        gc.collect()
        # 设置模型为gate_only模式（已经在set_training_phase中设置）
        self.model.train()
        # 获取所有任务组加载器
        task_loaders = self.task_group_loader.get_all_loaders()
        if self.rank == 0:
            print(f"[INFO] 【门网络训练阶段】开始，共有 {len(task_loaders)} 个任务组")
        
        # 初始化统计
        total_loss = 0.0
        total_correct_routing = 0.0  # 路由正确率
        total_samples = 0.0
        total_batches = 0
        
        # 【新增】记录每个任务组的门网络性能
        group_routing_accuracy = {}
        
        # 为每个任务组训练
        for group_id, loader in task_loaders.items():
            
            # 获取当前任务组对应的专家索引
            expert_id = self._get_expert_id_for_group(group_id)
            if expert_id is None:
                continue

            if self.rank == 0:
                print(f"[INFO] 训练门网络：任务组 {group_id} -> 专家 {expert_id}")
            
            # 组内统计
            group_correct = 0
            group_samples = 0
            
            if self.rank == 0:
                group_bar = tqdm(loader, desc=f'Gate-Only | Group {group_id} -> Expert {expert_id} | Epoch {global_epoch+1}/{num_epochs}')
            else:
                group_bar = loader
            
            for batch_idx, (images, labels) in enumerate(group_bar):
                images, labels = images.to(self.rank), labels.to(self.rank)
                
                # 【关键】前向传播，只获取门网络权重
                outputs = self.model(images)
                gate_weights = outputs.get('moe_gating_weights', None)
                
                if gate_weights is None:
                    print(f"[WARNING] 未获取到门权重，跳过批次")
                    continue
                
                # 【计算门网络损失】目标：让门网络将当前任务组的图像路由到对应的专家
                # 创建目标：每个样本都应该选择当前任务组对应的专家
                # gate_weights形状: [batch_size, num_experts]
                batch_size = images.size(0)
                target_expert = torch.full((batch_size,), expert_id, 
                                        dtype=torch.long, device=self.rank)
                
                if self.rank == 0:
                    print (f"{50 * '##'}")
                    print(expert_id)
                    print(target_expert)

                # 使用交叉熵损失训练门网络
                routing_loss = F.cross_entropy(gate_weights, target_expert)
                
                # 反向传播（只更新门网络参数）
                self.optimizer.zero_grad()
                routing_loss.backward()
                self.optimizer.step()
                
                # 统计路由准确率
                with torch.no_grad():
                    _, predicted_expert = torch.max(gate_weights, 1)
                    correct_routing = (predicted_expert == target_expert).sum().item()
                    
                    # 累加统计
                    total_loss += routing_loss.item()
                    total_correct_routing += correct_routing
                    total_samples += batch_size
                    total_batches += 1
                    
                    # 组内统计
                    group_correct += correct_routing
                    group_samples += batch_size
                
                if self.rank == 0:
                    current_acc = 100 * group_correct / group_samples if group_samples > 0 else 0
                    group_bar.set_postfix({
                        'loss': f'{routing_loss.item():.4f}',
                        'group': group_id,
                        'target_expert': expert_id,
                        'routing_acc': f'{current_acc:.2f}%'
                    })
            
            # 记录当前任务组的门网络性能
            if group_samples > 0:
                group_accuracy = 100 * group_correct / group_samples
                group_routing_accuracy[group_id] = group_accuracy
                
                if self.rank == 0:
                    print(f"[INFO] 任务组 {group_id}: 门网络路由准确率 {group_accuracy:.2f}%")
        
        # 分布式聚合指标
        if self.world_size > 1:
            # 同步所有进程的统计
            total_loss_tensor = torch.tensor(total_loss, device=self.rank)
            total_correct_tensor = torch.tensor(total_correct_routing, device=self.rank)
            total_samples_tensor = torch.tensor(total_samples, device=self.rank)
            
            dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_correct_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_samples_tensor, op=dist.ReduceOp.SUM)
            
            total_loss = total_loss_tensor.item() / self.world_size
            total_correct_routing = total_correct_tensor.item() / self.world_size
            total_samples = total_samples_tensor.item() / self.world_size
        
        # 计算全局平均指标
        global_avg_loss = total_loss / total_batches if total_batches > 0 else 0
        global_avg_routing_acc = 100 * total_correct_routing / total_samples if total_samples > 0 else 0
        
        if self.rank == 0:
            print(f"[INFO] 门网络训练阶段完成:")
            print(f"  平均路由损失: {global_avg_loss:.4f}")
            print(f"  平均路由准确率: {global_avg_routing_acc:.2f}%")
            
            # 打印每个任务组的详细路由准确率
            if group_routing_accuracy:
                print(f"  各任务组路由准确率:")
                for group_id, acc in group_routing_accuracy.items():
                    print(f"    任务组 {group_id}: {acc:.2f}%")
        
        # 返回训练指标
        train_metrics = {
            'train_loss': global_avg_loss,
            'train_routing_acc': global_avg_routing_acc,
            'train_lce_raw_loss': 0.0,
            'train_reg_loss': 0.0,
            'train_entropy_loss': 0.0,
            'train_balance_loss': 0.0,
            'train_acc': 0.0,  # 分类准确率在这个阶段不重要
        }
        
        return global_avg_loss, train_metrics

    # 在 【20206年1月7日增加】
    def validate_gate_routing(self, global_epoch=None):
        """专门验证门网络路由准确率"""
        self.model.eval()
        self.model.module.set_expert_activation(None)  # 激活所有专家
        
        task_loaders = self.task_group_loader.get_all_loaders()
        group_routing_stats = {}
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for group_id, loader in task_loaders.items():
                expert_id = self._get_expert_id_for_group(group_id)
                if expert_id is None:
                    continue
                
                group_correct = 0
                group_samples = 0
                
                for images, _ in loader:
                    images = images.to(self.rank)
                    
                    # 获取门网络权重
                    outputs = self.model(images)
                    gate_weights = outputs.get('moe_gating_weights', None)
                    
                    if gate_weights is None:
                        continue
                    
                    # 计算路由准确率
                    batch_size = images.size(0)
                    target = torch.full((batch_size,), expert_id, 
                                      dtype=torch.long, device=self.rank)
                    _, predicted = torch.max(gate_weights, 1)
                    correct = (predicted == target).sum().item()
                    
                    group_correct += correct
                    group_samples += batch_size
                
                # 记录当前任务组统计
                if group_samples > 0:
                    group_acc = 100 * group_correct / group_samples
                    group_routing_stats[group_id] = {
                        'accuracy': group_acc,
                        'samples': group_samples,
                        'expert_id': expert_id
                    }
                    
                    total_correct += group_correct
                    total_samples += group_samples
        
        # 计算总体准确率
        overall_acc = 100 * total_correct / total_samples if total_samples > 0 else 0
        
        if self.rank == 0:
            title = f"[门网络路由验证]" if global_epoch is None else f"[门网络路由验证] Epoch {global_epoch+1}"
            print(f"\n{title}")
            print(f"  总体路由准确率: {overall_acc:.2f}%")
            
            # 按准确率排序显示
            sorted_groups = sorted(group_routing_stats.items(), 
                                  key=lambda x: x[1]['accuracy'], 
                                  reverse=True)
            
            print(f"  各任务组路由准确率:")
            for group_id, stats in sorted_groups:
                print(f"    任务组 {group_id} -> 专家 {stats['expert_id']}: "
                      f"{stats['accuracy']:.2f}% ({stats['samples']}个样本)")
            
            # 识别问题任务组
            problem_groups = [(gid, stats) for gid, stats in group_routing_stats.items() 
                             if stats['accuracy'] < 50]
            if problem_groups:
                print(f"\n  ⚠️ 低路由准确率任务组（<50%）:")
                for group_id, stats in problem_groups:
                    print(f"    任务组 {group_id}: {stats['accuracy']:.2f}%")
        
        return overall_acc, group_routing_stats

    def validate(self, global_epoch, num_epochs, phase_name):
        """标准验证阶段"""
        
        # 确保所有专家激活
        self.model.module.set_expert_activation(None)
        self.model.eval()
        
        val_loss = 0.0
        val_lce_raw_loss = 0.0
        val_reg_loss = 0.0
        val_entropy_loss = 0.0
        val_balance_loss = 0.0
        correct = 0
        total = 0
        
        if self.rank == 0:
            val_bar = tqdm(self.val_loader, desc=f'Phase {phase_name} | Epoch {global_epoch+1}/{num_epochs} [Val]')
        else:
            val_bar = self.val_loader
            
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(val_bar):
                images, labels = images.to(self.rank), labels.to(self.rank)
                
                outputs = self.model(images)
                
                loss, lce_raw_loss, reg_loss, reg_components = compute_loss(
                    self.rank, outputs, labels, TrainingConfig.LAMBDA
                )
                
                val_loss += loss.item()
                val_lce_raw_loss += lce_raw_loss.item()
                val_reg_loss += reg_loss.item()
                val_entropy_loss += reg_components.get('entropy_loss', 0)
                val_balance_loss += reg_components.get('balance_loss', 0)

                _, predicted = torch.max(outputs['logits_raw'].data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                if self.rank == 0:
                    current_acc = 100 * correct / total if total > 0 else 0
                    current_loss = val_loss / (batch_idx + 1)
                    val_bar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                        'lce_raw': f'{lce_raw_loss.item():.4f}',
                        'reg_loss': f'{reg_loss.item():.4f}',
                        'acc': f'{current_acc:.2f}%',
                        'avg_loss': f'{current_loss:.4f}'
                    })
        
        # 计算本地验证指标
        num_val_batches = len(self.val_loader)
        local_val_metrics = {
            'val_loss': val_loss / num_val_batches,
            'val_lce_raw_loss': val_lce_raw_loss / num_val_batches,
            'val_reg_loss': val_reg_loss / num_val_batches,
            'val_entropy_loss': val_entropy_loss / num_val_batches,
            'val_balance_loss': val_balance_loss / num_val_batches,
            'val_acc': 100 * correct / total if total > 0 else 0
        }
        
        # 同步并聚合所有进程的验证指标
        global_val_metrics = self._gather_scalar_metrics(local_val_metrics)
        
        if self.rank == 0:
            print(f"[INFO] 标准验证完成 (全局平均): 准确率 {global_val_metrics['val_acc']:.2f}%")
            print(f"[INFO] 验证损失: {global_val_metrics['val_loss']:.4f}, "
                  f"正则损失: {global_val_metrics['val_reg_loss']:.4f}")
        
        return global_val_metrics

    def _gather_scalar_metrics(self, local_metrics):
        """收集所有进程的标量指标并计算全局平均值"""
        if self.world_size == 1:
            return local_metrics
        
        global_metrics = {}
        
        for key, value in local_metrics.items():
            # 【2025-11-18修复】使用正确的设备
            tensor_value = torch.tensor(value, dtype=torch.float32, device=self.rank)
            reduced_tensor = self._reduce_tensor(tensor_value, self.world_size, op='mean')
            global_metrics[key] = reduced_tensor.item()
        
        return global_metrics

    def _reduce_tensor(self, tensor, world_size, op='mean'):
        """在所有进程中同步并聚合张量"""
        if world_size > 1:
            tensor = tensor.clone()
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            if op == 'mean':
                tensor /= world_size
        return tensor

    def train(self, num_epochs=None):
        """主训练循环"""

        if num_epochs is None:
            num_epochs = TrainingConfig.NUM_EPOCHS
        
        # 获取训练阶段配置 - 根据是否启用MoE决定
        use_task_groups = TrainingConfig.USE_MOE and self.task_group_loader is not None
        training_phases = PhaseConfig.get_training_phases(use_task_groups)
        
        if self.rank == 0:
            print(f"[INFO] 训练配置: USE_MOE={TrainingConfig.USE_MOE}, 使用任务组={use_task_groups}")
            print(f"[INFO] 任务组加载器: {'已创建' if self.task_group_loader is not None else '未创建'}")
            print(f"[INFO] 训练阶段: {[phase['name'] for phase in training_phases]}")
            print(f"[INFO] 总epoch数: {num_epochs}")
        
            # 初始化结果文件
            try:
                results_file = os.path.join(self.save_dir, 'training_results.csv')
                with open(results_file, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'epoch', 'train_loss', 'train_lce_raw_loss', 'train_reg_loss', 
                        'train_entropy_loss', 'train_balance_loss', 'train_acc', 
                        'train_routing_acc',  # 【新增】路由准确率列
                        'val_loss', 'val_lce_raw_loss', 'val_reg_loss', 'val_entropy_loss', 
                        'val_balance_loss', 'val_acc', 'epoch_time', 'timestamp', 'training_phase'
                    ])
                print(f"[INFO] 结果文件已创建: {results_file}")
            except Exception as e:
                print(f"[ERROR] 创建结果文件失败: {e}")
        
        current_phase_start = 0
        
        # 新增：跟踪上一阶段最佳模型路径
        prev_best_model_path = None

        for phase_idx, phase_config in enumerate(training_phases):
            phase_name = phase_config["name"]
            phase_epochs = phase_config["epochs"]
            training_phase = phase_config["phase"]
            use_task_groups = phase_config["use_task_groups"]
            

            # 🔥 关键改动1：重置当前阶段最佳指标（避免跨阶段指标混淆）
            self.best_val_acc = -float('inf')  # 重置为负无穷
            
            # 🔥 关键改动2：加载上一阶段的最佳模型（非第一个阶段）
            if phase_idx > 0 and prev_best_model_path is not None:
                # 获取上一阶段的英文名称
                prev_phase_name = training_phases[phase_idx-1]["name"]
                prev_best_model_path = os.path.join(self.save_dir, f'best_model_{prev_phase_name}.pth')
                # 等待5秒钟
                time.sleep(5)
                # 添加文件存在性检查
                if not os.path.exists(prev_best_model_path):
                    raise FileNotFoundError(
                        f"最佳模型文件不存在! 请检查: {prev_best_model_path}\n"
                        "解决方案: 1. 确认main.py中training_phases使用英文\n"
                        "         2. 删除./checkpoints目录重新训练"
                    )
                
                print(f"[Stage {phase_config['name']}] Loading best model: {prev_best_model_path}")
                checkpoint = torch.load(prev_best_model_path)
                self.model.load_state_dict(checkpoint['model_state_dict'])

            # 🔥 关键改动3：每个阶段独立初始化优化器（避免权重污染）
            self._init_optimizer()
            
            if self.rank == 0:
                print(f"\n{'='*60}")
                print(f"开始训练阶段: {phase_name}")
                print(f"阶段配置: {phase_epochs}个epoch, 模式: {training_phase}")
                print(f"使用任务组数据: {use_task_groups}")
                print(f"阶段epoch范围: {current_phase_start} - {current_phase_start + phase_epochs - 1}")
                print(f"{'='*60}")
            
            # 设置训练阶段 - 只在启用MoE时设置
            if TrainingConfig.USE_MOE:
                try:
                    self.model.module.set_training_phase(training_phase)
                    if self.rank == 0:
                        print(f"[INFO] {phase_name}阶段: 设置训练模式为 {training_phase}")
                except Exception as e:
                    if self.rank == 0:
                        print(f"[WARNING] 设置训练阶段失败: {e}")
            else:
                if self.rank == 0:
                    print(f"[INFO] MoE未启用，跳过训练阶段设置")
            
            # 在阶段开始前进行一次同步
            if self.world_size > 1:
                try:
                    dist.barrier()
                    if self.rank == 0:
                        print(f"[INFO] 阶段开始前进程同步完成")
                except Exception as e:
                    if self.rank == 0:
                        print(f"[WARNING] 阶段开始同步失败: {e}")
            
            for epoch in range(phase_epochs):
                global_epoch = current_phase_start + epoch
                epoch_start_time = time.time()

                # 设置epoch用于分布式采样器
                try:
                    self.train_sampler.set_epoch(global_epoch)
                except Exception as e:
                    if self.rank == 0:
                        print(f"[WARNING] 设置sampler epoch失败: {e}")
                 
                # 根据阶段选择训练数据
                try:

                    if use_task_groups and self.task_group_loader is not None:
                        # 【2025-11-18修改】专家专业化阶段使用新的训练方法
                        if training_phase == "expert_only":
                            phase_train_loss, phase_train_metrics = self.train_with_task_groups(
                                global_epoch, num_epochs, phase_name
                            )
                        elif training_phase == "gate_only":  # 【新增】门网络训练阶段
                            print(f"{'*'*30}增强门网络开始训练{'*'*30}")
                            phase_train_loss, phase_train_metrics = self.train_enhanced_gate_network(
                                global_epoch, num_epochs, phase_name
                            )
                        else:
                            phase_train_loss, phase_train_metrics = self.train_with_full_data(
                                global_epoch, num_epochs, phase_name
                            )
                    else:
                        phase_train_loss, phase_train_metrics = self.train_with_full_data(
                            global_epoch, num_epochs, phase_name
                        )
                except Exception as e:
                    if self.rank == 0:
                        print(f"[ERROR] 训练过程失败: {e}")
                    continue
                
                # 【2025-11-18修改】验证阶段选择
                try:
                    if training_phase == "expert_only" and use_task_groups and self.task_group_loader is not None:
                        # 专家专业化阶段使用专门的验证方法
                        val_metrics = self.validate_with_task_groups(global_epoch, num_epochs, phase_name)
                    elif training_phase == "gate_only":
                        # 【新增】门网络阶段使用专门的路由验证
                        routing_acc, routing_stats = self.validate_gate_routing(global_epoch)
                        val_metrics = {
                            'val_loss': phase_train_loss,  # 使用训练损失作为验证损失
                            'val_lce_raw_loss': 0.0,
                            'val_reg_loss': 0.0,
                            'val_entropy_loss': 0.0,
                            'val_balance_loss': 0.0,
                            'val_acc': routing_acc  # 使用路由准确率作为验证指标
                        }
                    else:
                        # 其他阶段使用标准验证
                        val_metrics = self.validate(global_epoch, num_epochs, phase_name)
                except Exception as e:
                    if self.rank == 0:
                        print(f"[ERROR] 验证过程失败: {e}")
                    val_metrics = {
                        'val_loss': 0.0, 'val_lce_raw_loss': 0.0, 'val_reg_loss': 0.0, 'val_entropy_loss': 0.0,
                        'val_balance_loss': 0.0, 'val_acc': 0.0
                    }
                
                # 记录训练指标
                for key in phase_train_metrics:
                    self.history[key].append(phase_train_metrics[key])
                
                # 更新验证历史记录
                for key in val_metrics:
                    self.history[key].append(val_metrics[key])
                
                # 记录epoch时间和训练阶段
                epoch_time = time.time() - epoch_start_time
                self.history['epoch_times'].append(epoch_time)
                self.history['training_phases'].append(training_phase)
                
                # 🔥 关键改动4：保存当前阶段的最佳模型（路径包含阶段名）
                if val_metrics['val_acc'] > self.best_val_acc:
                    self.best_val_acc = val_metrics['val_acc']
                    # 生成当前阶段专用的最佳模型路径
                    best_model_path = os.path.join(self.save_dir, f'best_model_{phase_name}.pth')

                    save_checkpoint(self.model, self.optimizer, 
                        global_epoch, val_metrics['val_acc'], 
                        self.history, training_phase, 
                        best_model_path  # 使用阶段专用路径
                    )

                    if self.rank == 0:
                        print(f"************保存最佳模型{best_model_path}成功***********")
                    # 更新上一阶段最佳模型路径（用于下一阶段）
                    prev_best_model_path = best_model_path
                
                # 学习率调度
                try:
                    self.scheduler.step()
                except Exception as e:
                    if self.rank == 0:
                        print(f"[WARNING] 学习率调度失败: {e}")
                
                # 主进程保存结果和日志
                if self.rank == 0:
                    # 保存最新模型
                    try:
                        save_checkpoint(
                            self.model, self.optimizer, global_epoch,
                            val_metrics['val_acc'], self.history, training_phase,
                            os.path.join(self.save_dir, 'latest_model.pth')
                        )
                    except Exception as e:
                        print(f"[ERROR] 保存最新模型失败: {e}")
                    
                    # 记录结果到CSV
                    try:
                        with open(results_file, 'a', newline='', encoding='utf-8') as f:
                            writer = csv.writer(f)
                            writer.writerow([
                                global_epoch + 1,
                                phase_train_metrics['train_loss'],
                                phase_train_metrics['train_lce_raw_loss'],
                                phase_train_metrics['train_reg_loss'],
                                phase_train_metrics['train_entropy_loss'],
                                phase_train_metrics['train_balance_loss'],
                                # phase_train_metrics['train_acc'],
                                phase_train_metrics.get('train_acc', 0.0),  # 【修改】使用get方法
                                phase_train_metrics.get('train_routing_acc', 0.0),  # 【修改】使用get方法
                                val_metrics['val_loss'],
                                val_metrics['val_lce_raw_loss'],
                                val_metrics['val_reg_loss'],
                                val_metrics['val_entropy_loss'],
                                val_metrics['val_balance_loss'],
                                val_metrics['val_acc'],
                                epoch_time,
                                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                training_phase
                            ])
                    except Exception as e:
                        print(f"[ERROR] 记录结果到CSV失败: {e}")
                    
                    # 打印epoch信息
                    try:
                        log_metrics(global_epoch, num_epochs, phase_train_metrics, val_metrics, 
                                self.best_val_acc, epoch_time, training_phase)
                    except Exception as e:
                        print(f"[ERROR] 打印指标失败: {e}")
                
                # 清理缓存
                try:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                except Exception as e:
                    if self.rank == 0:
                        print(f"[WARNING] 清理缓存失败: {e}")
            
            current_phase_start += phase_epochs
        
        # 保存最终结果
        if self.rank == 0:
            try:
                self._save_final_results()
            except Exception as e:
                print(f"[ERROR] 保存最终结果失败: {e}")
        
        # 清理分布式进程组
        if self.world_size > 1:
            try:
                dist.destroy_process_group()
                if self.rank == 0:
                    print("[INFO] 分布式进程组已清理")
            except Exception as e:
                if self.rank == 0:
                    print(f"[WARNING] 清理分布式进程组失败: {e}")
        
        return self.history

    """【11月18日增加】"""
    def _create_val_task_group_loader(self):
        """创建验证集任务组数据加载器 - 确保正确分布式采样"""
        try:
            import pickle
            with open(self.task_group_file, 'rb') as f:
                task_groups_data = pickle.load(f)
            
            if self.rank == 0:
                print(f"[INFO] 验证集任务组文件加载成功，数据类型: {type(task_groups_data)}")
            
            # 统一处理不同的数据结构
            task_groups = None
            if isinstance(task_groups_data, dict):
                task_groups = task_groups_data
            elif isinstance(task_groups_data, (list, tuple)):
                task_groups = {i: group for i, group in enumerate(task_groups_data)}
            else:
                if self.rank == 0:
                    print(f"[ERROR] 不支持的任务组数据格式: {type(task_groups_data)}")
                return None
            
            if task_groups:
                # 使用验证集的class_to_idx
                class_to_idx = getattr(self.val_dataset, 'class_to_idx', {})
                
                # 设置验证集专用缓存目录
                cache_dir = os.path.join(self.save_dir, "val_task_group_cache") if TrainingConfig.USE_CACHE else None
                
                # 【关键修复】为验证集创建专门的分布式采样器
                val_sampler = DistributedSampler(
                    self.val_dataset,
                    num_replicas=self.world_size,
                    rank=self.rank,
                    shuffle=False  # 验证集不shuffle
                )
                
                # 【关键修复】创建验证集任务组加载器，传入分布式采样器
                return EfficientTaskGroupDataLoader(
                    self.val_dataset,  # 使用验证集
                    task_groups,
                    class_to_idx,
                    batch_size=max(4, TrainingConfig.BATCH_SIZE // self.world_size),
                    cache_dir=cache_dir,
                    num_workers=TrainingConfig.NUM_WORKERS,
                    rank=self.rank,
                    sampler=val_sampler,  # 传入分布式采样器
                    is_validation=True   # 标记为验证集
                )
        except Exception as e:
            if self.rank == 0:
                print(f"[ERROR] 创建验证集任务组数据加载器失败: {e}")
                import traceback
                traceback.print_exc()
        
        return None

    """【11月18日增加】"""
    def _get_empty_val_metrics(self):
        """返回空的验证指标"""
        return {
            'val_loss': 0.0, 'val_lce_raw_loss': 0.0, 'val_reg_loss': 0.0, 'val_entropy_loss': 0.0,
            'val_balance_loss': 0.0, 'val_acc': 0.0
        }

    # 【2026年1月8日新增】
    def train_enhanced_gate_network(self, global_epoch, num_epochs, phase_name):
        """
        增强版门网络训练
        """
        self.model.train()
        
        # 设置门网络训练模式
        self.model.module.moe.set_training_mode("gate_only")
        
        total_loss = 0.0
        total_routing_correct = 0
        total_samples = 0
        total_batches = 0
        
        task_loaders = self.task_group_loader.get_all_loaders()
        
        if self.rank == 0:
            print(f"[INFO] 【增强门网络训练阶段】开始，共有 {len(task_loaders)} 个任务组")
        
        # 为每个任务组训练
        for group_id, loader in task_loaders.items():
            expert_id = self._get_expert_id_for_group(group_id)
            if expert_id is None:
                continue
            
            if self.rank == 0:
                group_bar = tqdm(loader, desc=f'Enhanced Gate | Group {group_id} -> Expert {expert_id}')
            else:
                group_bar = loader
            
            for batch_idx, (images, labels) in enumerate(group_bar):
                images, labels = images.to(self.rank), labels.to(self.rank)
                
                # 前向传播
                outputs = self.model(images)
                gate_weights = outputs.get('moe_gating_weights', None)
                
                if gate_weights is None:
                    print(f"[WARNING] 未获取到门权重，跳过批次")
                    continue
                
                # 【关键】门网络训练目标
                batch_size = images.size(0)
                
                # 方法1：硬目标（one-hot）
                hard_targets = torch.full((batch_size,), expert_id, 
                                        dtype=torch.long, device=self.rank)
                
                # 方法2：软目标（考虑相似任务组）
                soft_targets = self._create_soft_targets(group_id, expert_id, batch_size)
                
                # 组合损失
                hard_loss = F.cross_entropy(gate_weights, hard_targets)
                soft_loss = F.kl_div(F.log_softmax(gate_weights, dim=1), soft_targets)
                
                # 动态调整硬/软损失权重
                epoch_progress = global_epoch / num_epochs
                hard_weight = max(0.5, 1.0 - epoch_progress * 0.5)  # 从1.0逐渐降到0.5
                soft_weight = 1.0 - hard_weight
                
                routing_loss = hard_weight * hard_loss + soft_weight * soft_loss
                
                # 反向传播
                self.optimizer.zero_grad()
                routing_loss.backward()
                
                # 梯度裁剪（防止梯度爆炸）
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
                
                self.optimizer.step()
                
                # 统计
                with torch.no_grad():
                    _, predicted = torch.max(gate_weights, 1)
                    correct = (predicted == hard_targets).sum().item()
                    
                    total_loss += routing_loss.item()
                    total_routing_correct += correct
                    total_samples += batch_size
                    total_batches += 1
                
                # 进度更新
                if self.rank == 0 and batch_idx % 10 == 0:
                    current_acc = 100 * total_routing_correct / total_samples if total_samples > 0 else 0
                    group_bar.set_postfix({
                        'loss': f'{routing_loss.item():.4f}',
                        'acc': f'{current_acc:.2f}%',
                        'hard_w': f'{hard_weight:.2f}'
                    })
        
        # 计算指标
        avg_loss = total_loss / total_batches if total_batches > 0 else 0
        avg_routing_acc = 100 * total_routing_correct / total_samples if total_samples > 0 else 0
    
        # 返回训练指标
        train_metrics = {
            'train_loss': avg_loss,
            'train_routing_acc': avg_routing_acc,
            'train_lce_raw_loss': 0.0,
            'train_reg_loss': 0.0,
            'train_entropy_loss': 0.0,
            'train_balance_loss': 0.0,
            'train_acc': 0.0
        }
        
        if self.rank == 0:
            print(f"\n[增强门网络训练] Epoch {global_epoch+1}")
            print(f"  路由准确率: {avg_routing_acc:.2f}%")
            print(f"  平均损失: {avg_loss:.4f}")
        
        return avg_loss, train_metrics

    def _save_final_results(self):
        """保存最终训练结果"""
        # 保存训练历史
        final_history_file = os.path.join(self.save_dir, 'final_training_history.json')
        with open(final_history_file, 'w') as f:
            json.dump(self.history, f, indent=4)
        
        # 保存训练总结
        summary = {
            'total_training_time': sum(self.history['epoch_times']),
            'average_epoch_time': np.mean(self.history['epoch_times']),
            'best_val_accuracy': self.best_val_acc,
            'final_train_accuracy': self.history['train_acc'][-1] if self.history['train_acc'] else 0,
            'final_val_accuracy': self.history['val_acc'][-1] if self.history['val_acc'] else 0,
            'final_epoch': TrainingConfig.NUM_EPOCHS,
            'task_group_file': self.task_group_file,
            'training_strategy': TrainingConfig.TRAINING_STRATEGY,
            'use_cache': TrainingConfig.USE_CACHE
        }
        
        summary_file = os.path.join(self.save_dir, 'training_summary.json')
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=4)
        
        if self.rank == 0:
            print(f"[INFO] 最终训练历史已保存: {final_history_file}")
            print(f"[INFO] 训练总结已保存: {summary_file}")
            print(f"[SUCCESS] 训练完成! 最佳验证准确率: {self.best_val_acc:.2f}%")


        """检查并平衡门网络"""
        if not TrainingConfig.USE_MOE:
            return
            
        model_to_check = self.model.module if hasattr(self.model, 'module') else self.model
        
        for name, module in model_to_check.named_modules():
            if hasattr(module, 'get_gate_stats'):
                stats = module.get_gate_stats()
                
                if self.rank == 0:
                    print(f"\n[门网络诊断] Epoch {epoch}")
                    print(f"  专家使用率: {stats['expert_usage']}")
                    print(f"  门权重范围: [{stats['min_weight']:.4f}, {stats['max_weight']:.4f}]")
                    print(f"  门权重均值: {stats['mean_weight']:.4f}")
                    
                    # 检查是否严重不均衡
                    max_usage = max(stats['expert_usage'])
                    if max_usage > 0.8:  # 如果某个专家使用率超过80%
                        print(f"  ⚠️ 警告: 专家 {stats['expert_usage'].index(max_usage)} 使用率过高!")
                        
                        # 强制重新初始化门网络
                        print(f"  🔧 强制重新初始化门网络...")
                        module.reinitialize_gate()