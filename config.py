import os
from pathlib import Path

# 数据路径配置
class PathConfig:
    DATA_DIR = "/home/root-user/datasets/food-101"
    CLASSES_FILE = "/home/root-user/datasets/food-101/meta/classes.txt"
    TEXT_EMBEDDINGS_PATH = "./data/food101_class_embeddings.pkl"
    TASK_GROUP_FILE = "./improved_food101_task_groups.pkl"
    TASK_GROUP_EMBEDDING = "./food101_group_embeddings.pkl"
    SAVE_DIR = "./checkpoints"
    CACHE_DIR = "./task_group_cache"

# 训练超参数配置
class TrainingConfig:
    # 基础参数
    NUM_EPOCHS = 150
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001
    WORLD_SIZE = 2
    
    # 温度系数
    TEMP = 5.0

    # 损失权重
    LAMBDA = 2.0
    GAMMA = 0.7
    
    # 模型参数
    NUM_CLASSES = 101
    TEXT_ENCODER = "openai/clip-vit-base-patch32"
    VISION_ENCODER = "senet154"
    
    # 功能开关
    USE_MOE = True
    
    FINE_TUNE_VISION = True
    FINE_TUNE_TEXT = False
    
    # 训练策略
    TRAINING_STRATEGY = "progressive"  # "progressive" or "joint"
    USE_CACHE = True
    CLEAR_CACHE = False
    VALIDATE_CACHE = True
    
    # 数据加载
    NUM_WORKERS = 8
    PIN_MEMORY = True

    TOP_K = 8

    USE_ENHANCED_GATE = True  # 是否使用增强版门网络
    GATE_HIDDEN_DIM = 768     # 门网络隐藏维度
    GATE_NUM_HEADS = 8        # 注意力头数
    GATE_DROPOUT = 0.1        # 门网络dropout率

    # 训练策略调整
    GATE_TRAINING_EPOCHS = 50  # 门网络训练epoch数
       
# 在 config.py 的 PhaseConfig 类中修改
class PhaseConfig:
    @staticmethod
    def get_training_phases(use_task_groups=True):
        if use_task_groups:
            return [
                {"name": "expert_only", "epochs": 50, "phase": "expert_only", "use_task_groups": True},
                {"name": "gate_only", "epochs": 50, "phase": "gate_only", "use_task_groups": True}, 
                {"name": "joint", "epochs": 50, "phase": "joint", "use_task_groups": False}
            ]
        else:
            # 当不启用MoE时，只使用完整的联合训练
            return [
                {"name": "标准训练", "epochs": TrainingConfig.NUM_EPOCHS, "phase": "joint", "use_task_groups": False}
            ]

# 图像预处理配置
class TransformConfig:
    IMAGE_SIZE = 224
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]