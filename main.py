import torch
import torch.multiprocessing as mp
import os
from datetime import datetime
from config import TrainingConfig, PathConfig
from data_loader import Food101Dataset, get_transforms#, validate_dataset
from model.taden import TADEN
from trainer import Trainer
from utils import setup_environment, save_training_config, save_model_statistics, check_cache_status  
from data_loader import EfficientTaskGroupDataLoader

def setup_gpu_environment():
    """设置GPU环境，确保每个进程使用不同的GPU"""
    import os
    # 清除可能存在的环境变量冲突
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        print(f"[INFO] 当前CUDA_VISIBLE_DEVICES: {os.environ['CUDA_VISIBLE_DEVICES']}")
    else:
        # 如果没有设置，使用所有可用GPU
        import torch
        num_gpus = torch.cuda.device_count()
        if num_gpus > 0:
            gpu_ids = ','.join(str(i) for i in range(num_gpus))
            os.environ['CUDA_VISIBLE_DEVICES'] = gpu_ids
            print(f"[INFO] 自动设置CUDA_VISIBLE_DEVICES为: {gpu_ids}")

def main():
    """主函数"""
    # 设置环境
    setup_environment()
    setup_gpu_environment()
    
    # 检查可用GPU数量
    worLd_size = torch.cuda.device_count()
    if worLd_size == 0:
        print("[ERROR] 没有找到可用的GPU")
        return
    elif worLd_size < TrainingConfig.WORLD_SIZE:
        print(f"[WARNING] 请求的GPU数量({TrainingConfig.WORLD_SIZE})超过可用GPU数量({worLd_size})，使用{worLd_size}个GPU")
        TrainingConfig.WORLD_SIZE = worLd_size
    
    print(f"[INFO] 使用 {TrainingConfig.WORLD_SIZE} 个GPU进行训练")
    
    # 创建数据集
    print("[INFO] 创建数据集...")
    train_dataset = Food101Dataset(
        data_dir=PathConfig.DATA_DIR, 
        split='train', 
        transform=get_transforms('train')
    )
    
    val_dataset = Food101Dataset(
        data_dir=PathConfig.DATA_DIR, 
        split='test',
        transform=get_transforms('val')
    )
    
    # 验证数据集
    # validate_dataset(train_dataset, "训练集")
    # validate_dataset(val_dataset, "验证集")

    
      
    # 设置多进程启动方法
    mp.set_start_method('spawn', force=True)
    
    # 启动分布式训练
    worLd_size = TrainingConfig.WORLD_SIZE
    
    mp.spawn(
        ddp_training_worker,
        args=(
            worLd_size,
            train_dataset,
            val_dataset,
        ),
        nprocs=worLd_size,
        join=True
    )

def ddp_training_worker(rank, worLd_size, train_dataset, val_dataset):
    """DDP训练工作进程"""
    print(f"[INFO] 启动训练进程 {rank}")
    
    # 在初始化DDP之前设置当前GPU设备
    torch.cuda.set_device(rank)

    # 当不使用MOE时，不需要进行任务分组
    task_group_file = PathConfig.TASK_GROUP_FILE if TrainingConfig.USE_MOE else None


    # 创建模型（在CPU上创建）
    model = TADEN(
        num_classes=TrainingConfig.NUM_CLASSES,
        clip_model_name=TrainingConfig.TEXT_ENCODER,
        vision_encoder_name=TrainingConfig.VISION_ENCODER,
        text_embeddings_path=PathConfig.TEXT_EMBEDDINGS_PATH,
        class_names_file=PathConfig.CLASSES_FILE,
        use_moe=TrainingConfig.USE_MOE,
        finetune_vison_encoder=TrainingConfig.FINE_TUNE_VISION,
        finetune_text_encoder=TrainingConfig.FINE_TUNE_TEXT,
        task_group_file=PathConfig.TASK_GROUP_FILE,
        top_k=TrainingConfig.TOP_K,
        rank=rank
    )

    # 输出模型参数
    from torchinfo import summary
    summary(model, input_size=(1, 3, 224, 224))
    
    # 创建训练器
    trainer = Trainer(
        rank=rank,
        world_size=TrainingConfig.WORLD_SIZE,
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        task_group_file=PathConfig.TASK_GROUP_FILE,
        save_dir=PathConfig.SAVE_DIR
    )
    
    # 保存训练配置（仅主进程）
    if rank == 0:
        config_dict = {
            'timestamp': datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
            'worLd_size': worLd_size,
            'num_epochs': TrainingConfig.NUM_EPOCHS,
            'batch_size': TrainingConfig.BATCH_SIZE,
            'lambda': TrainingConfig.LAMBDA,
            'gamma': TrainingConfig.GAMMA,
            'learning_rate': TrainingConfig.LEARNING_RATE,
            'save_dir': PathConfig.SAVE_DIR,
            'model_name': 'TADEN',
            'num_classes': TrainingConfig.NUM_CLASSES,
            'clip_model': TrainingConfig.TEXT_ENCODER,
            'image_encoder': TrainingConfig.VISION_ENCODER,
            'use_moe': TrainingConfig.USE_MOE,
            'finetune_vision_encoder': TrainingConfig.FINE_TUNE_VISION,
            'finetune_text_encoder': TrainingConfig.FINE_TUNE_TEXT,
            'task_group_file': PathConfig.TASK_GROUP_FILE,
            'training_strategy': TrainingConfig.TRAINING_STRATEGY,
            'use_cache': TrainingConfig.USE_CACHE,
            'top_k': TrainingConfig.TOP_K,
            'device': f'cuda:{rank}',
            'available_gpus': torch.cuda.device_count()
        }
        save_training_config(PathConfig.SAVE_DIR, config_dict)
        
        # 保存模型统计信息
        save_model_statistics(model, PathConfig.SAVE_DIR, rank)
    
    # 开始训练
    history = trainer.train()
    # 在 main.py 的 main 函数末尾添加
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
        print("[INFO] 分布式进程组已安全清理")
    
    return history

if __name__ == "__main__":
    main()