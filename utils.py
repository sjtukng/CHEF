import random
import torch
import torch.nn.functional as F
import torch.distributed as dist
import json
import csv
import os
import time
import shutil
from datetime import datetime
import numpy as np

def compute_loss(rank, outputs, labels, lamda=0.1):
    """计算总损失和各个损失分量"""
    zv = outputs['zv']
    logits_raw = outputs['logits_raw']
    
    # 获取正则化损失和组件
    reg_loss = outputs.get('moe_reg_loss', torch.tensor(0.0, device=rank))
    reg_components = outputs.get('moe_reg_components', {})
    
    lce_raw = F.cross_entropy(logits_raw, labels)
    
    # 调整损失权重，增强正则化
    total_loss = lce_raw + lamda * reg_loss
    
    return total_loss, lce_raw, reg_loss, reg_components

def reduce_tensor(tensor, world_size, op='mean'):
    """在所有进程中同步并聚合张量"""
    if world_size > 1:
        tensor = tensor.clone()
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        if op == 'mean':
            tensor /= world_size
    return tensor

def gather_scalar_metrics(metrics_dict, world_size, rank):
    """收集所有进程的标量指标并计算全局平均值"""
    if world_size == 1:
        return metrics_dict
    
    global_metrics = {}
    
    for key, value in metrics_dict.items():
        tensor_value = torch.tensor(value, dtype=torch.float32, device=rank)
        reduced_tensor = reduce_tensor(tensor_value, world_size, op='mean')
        global_metrics[key] = reduced_tensor.item()
    
    return global_metrics

def save_checkpoint(model, optimizer, epoch, val_acc, history, phase, path):
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        print("跳出返回跳出返回跳出返回跳出返回")
        return  
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_acc,
        'phase': phase,
        'history': history
    }  
    # 确保目录存在
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # 保存到临时文件
    temp_path = path + ".tmp"
    torch.save(checkpoint, temp_path) 
    # ✅ 关键修复：等待文件大小稳定
    start_time = time.time()
    while True:
        try:
            # 获取当前文件大小
            current_size = os.path.getsize(temp_path)
            time.sleep(0.1)  # 等待0.1秒
            # 检查文件大小是否稳定
            if os.path.getsize(temp_path) == current_size:
                break
            # 超时5秒
            if time.time() - start_time > 5:
                raise TimeoutError("File write timeout")
        except FileNotFoundError:
            time.sleep(0.1)
    # 原子重命名（确保文件完整）
    shutil.move(temp_path, path)
    # 确保日志立即输出
    print(f"[INFO] {phase} 保存最佳模型: {path} (准确率: {val_acc:.4f})", flush=True)

# def log_metrics(epoch, total_epochs, train_metrics, val_metrics, best_val_acc, epoch_time, training_phase):
#     """打印和记录训练指标"""
#     print(f'Epoch {epoch+1}/{total_epochs}:')
#     print(f'Train Loss: {train_metrics["train_loss"]:.4f} | Train Acc: {train_metrics["train_acc"]:.2f}%')
#     if train_metrics["train_reg_loss"] > 0:
#         print(f'Train Reg Loss: {train_metrics["train_reg_loss"]:.4f}')
#     print(f'Val Loss: {val_metrics["val_loss"]:.4f} | Val Acc: {val_metrics["val_acc"]:.2f}%')
#     if val_metrics["val_reg_loss"] > 0:
#         print(f'Val Reg Loss: {val_metrics["val_reg_loss"]:.4f}')
#     print(f'Best Val Acc: {best_val_acc:.2f}%')
#     print(f'Epoch Time: {epoch_time:.2f}s')
#     print(f'Training Phase: {training_phase}')
#     print('-' * 50)

# 【2026年1月7日修改】
def log_metrics(epoch, total_epochs, train_metrics, val_metrics, best_val_acc, epoch_time, training_phase):
    """打印和记录训练指标"""
    print(f'Epoch {epoch+1}/{total_epochs}:')
    print(f'Train Loss: {train_metrics.get("train_loss", 0.0):.4f}')
    
    if training_phase == "gate_only":
        # 门网络训练阶段：显示路由准确率
        routing_acc = train_metrics.get("train_routing_acc", 0.0)
        print(f'Train Routing Acc: {routing_acc:.2f}%')
    else:
        # 其他阶段：显示分类准确率
        train_acc = train_metrics.get("train_acc", 0.0)
        print(f'Train Acc: {train_acc:.2f}%')
    
    # 显示正则化损失
    train_reg_loss = train_metrics.get("train_reg_loss", 0.0)
    if train_reg_loss > 0:
        print(f'Train Reg Loss: {train_reg_loss:.4f}')
        if "train_entropy_loss" in train_metrics:
            print(f'  - Entropy Loss: {train_metrics.get("train_entropy_loss", 0.0):.4f}')
        if "train_balance_loss" in train_metrics:
            print(f'  - Balance Loss: {train_metrics.get("train_balance_loss", 0.0):.4f}')
        if "train_specialization_loss" in train_metrics:
            print(f'  - Specialization Loss: {train_metrics.get("train_specialization_loss", 0.0):.4f}')
    
    print(f'Val Loss: {val_metrics.get("val_loss", 0.0):.4f} | Val Acc: {val_metrics.get("val_acc", 0.0):.2f}%')
    val_reg_loss = val_metrics.get("val_reg_loss", 0.0)
    if val_reg_loss > 0:
        print(f'Val Reg Loss: {val_reg_loss:.4f}')
    print(f'Best Val Acc: {best_val_acc:.2f}%')
    print(f'Epoch Time: {epoch_time:.2f}s')
    print(f'Training Phase: {training_phase}')
    print('-' * 50)

def save_training_config(save_dir, config_dict):
    """保存训练配置到JSON文件"""
    config_file = os.path.join(save_dir, 'training_config.json')
    with open(config_file, 'w') as f:
        json.dump(config_dict, f, indent=4)
    print(f"[INFO] 训练配置已保存到: {config_file}")

def save_model_statistics(model, save_dir, rank=0):
    """保存模型参数统计信息"""
    if rank != 0:
        return
    
    total_params = 0
    trainable_params = 0
    frozen_params = 0
    
    module_stats = {}
    
    for name, param in model.named_parameters():
        num_params = param.numel()
        total_params += num_params
        
        if param.requires_grad:
            trainable_params += num_params
        else:
            frozen_params += num_params
        
        module_name = name.split('.')[0]
        if module_name not in module_stats:
            module_stats[module_name] = {'trainable': 0, 'frozen': 0}
        
        if param.requires_grad:
            module_stats[module_name]['trainable'] += num_params
        else:
            module_stats[module_name]['frozen'] += num_params
    
    # 保存统计信息到文件
    stats_file = os.path.join(save_dir, 'model_parameters_statistics.txt')
    with open(stats_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("模型参数统计\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("详细参数信息:\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'参数名称':<50} | {'参数数量':>12} | {'状态':>8}\n")
        f.write("-" * 80 + "\n")
        
        for name, param in model.named_parameters():
            num_params = param.numel()
            status = "可训练" if param.requires_grad else "冻结"
            if num_params > 1000:
                f.write(f"{name:<50} | {num_params:>12,} | {status:>8}\n")
        
        f.write("\n" + "-" * 80 + "\n")
        f.write("模块统计:\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'模块名称':<20} | {'可训练参数':>15} | {'冻结参数':>15} | {'总计':>15} | {'可训练比例':>12}\n")
        f.write("-" * 80 + "\n")
        
        for module_name, stats in module_stats.items():
            module_total = stats['trainable'] + stats['frozen']
            trainable_ratio = stats['trainable'] / module_total if module_total > 0 else 0
            f.write(f"{module_name:<20} | {stats['trainable']:>15,} | {stats['frozen']:>15,} | {module_total:>15,} | {trainable_ratio:>11.1%}\n")
        
        f.write("-" * 80 + "\n")
        f.write(f"{'总计':<20} | {trainable_params:>15,} | {frozen_params:>15,} | {total_params:>15,} | {trainable_params/total_params:>11.1%}\n")
        f.write("=" * 80 + "\n")
    
    print(f"[INFO] 参数统计已保存到: {stats_file}")


def setup_environment():
    """设置训练环境"""
    import os
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    os.environ['TORCH_DISTRIBUTED_DEBUG'] = 'DETAIL'

def check_gpu_environment(rank, world_size):
    """检查GPU环境配置"""
    print(f"[INFO] 进程 {rank} GPU检查:")
    print(f"  CUDA可用: {torch.cuda.is_available()}")
    print(f"  CUDA设备数量: {torch.cuda.device_count()}")
    print(f"  当前设备: {torch.cuda.current_device()}")
    print(f"  设备名称: {torch.cuda.get_device_name(rank) if rank < torch.cuda.device_count() else 'N/A'}")
    
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        print(f"  CUDA_VISIBLE_DEVICES: {os.environ['CUDA_VISIBLE_DEVICES']}")
    else:
        print(f"  CUDA_VISIBLE_DEVICES: 未设置")
    
    # 验证GPU分配
    if rank >= torch.cuda.device_count():
        raise ValueError(f"进程 {rank} 请求的GPU设备不存在，可用设备: {torch.cuda.device_count()}")
    
    # 测试GPU内存分配
    try:
        test_tensor = torch.randn(1000, 1000).cuda(rank)
        del test_tensor
        torch.cuda.empty_cache()
        print(f"  GPU {rank} 内存测试: 成功")
    except Exception as e:
        print(f"  GPU {rank} 内存测试: 失败 - {e}")
        raise

def manage_cache(cache_dir, action="info", rank=0):
    """管理缓存文件"""
    cache_path = Path(cache_dir)
    
    if action == "clear":
        if cache_path.exists():
            cache_files = list(cache_path.glob("all_groups_*.pkl"))
            meta_files = list(cache_path.glob("all_groups_*.meta.json"))
            
            for cache_file in cache_files:
                cache_file.unlink()
            
            for meta_file in meta_files:
                meta_file.unlink()
                
            if rank == 0:
                print(f"[INFO] 已清除缓存目录: {cache_dir} ({len(cache_files)} 个缓存文件)")
        else:
            if rank == 0:
                print(f"[INFO] 缓存目录不存在: {cache_dir}")
    
    elif action == "info":
        if not cache_path.exists():
            return "缓存目录不存在"
        
        cache_files = list(cache_path.glob("all_groups_*.pkl"))
        if not cache_files:
            return "没有缓存文件"
        
        info = f"缓存目录: {cache_dir}\n"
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

def _init_history(self):
    """初始化训练历史记录"""
    return {
        'train_loss': [], 'train_lce_raw_loss': [], 
        'train_lsim_loss': [], 'train_reg_loss': [], 'train_entropy_loss': [],
        'train_balance_loss': [], 'train_sparsity_loss': [], 'train_specialization_loss': [],
        'train_acc': [], 'val_loss': [], 'val_lce_raw_loss': [], 
        'val_lsim_loss': [], 'val_reg_loss': [], 'val_entropy_loss': [], 'val_balance_loss': [],
        'val_sparsity_loss': [], 'val_specialization_loss': [], 'val_acc': [], 'epoch_times': [],
        'training_phases': [],
        # 【2025-11-18新增】专家专业化阶段详细指标
        'expert_only_group_metrics': [],  # 训练阶段各任务组指标
        'expert_only_group_val_metrics': []  # 验证阶段各任务组指标
    }

def check_cache_status(cache_dir, dataset, task_groups, rank=0):
    """检查缓存状态"""
    from data_loader import EfficientTaskGroupDataLoader
    
    # 模拟创建数据加载器来检查缓存
    temp_loader = EfficientTaskGroupDataLoader(
        dataset, task_groups, dataset.class_to_idx, 
        batch_size=32, cache_dir=cache_dir, rank=rank
    )
    
    cache_info = temp_loader.get_cache_info()
    if rank == 0:
        print("\n" + "="*50)
        print("缓存状态检查")
        print("="*50)
        print(cache_info)
        print("="*50)
    
    return cache_info