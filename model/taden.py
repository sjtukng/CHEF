import os
import torch
import timm
import pickle
import torch.multiprocessing as mp
import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn
import numpy as np
from transformers import CLIPModel, CLIPTokenizer, CLIPVisionModel
from torchvision.models import resnet50, ResNet50_Weights
from pathlib import Path
from PIL import Image

from model.moe import MOE


"""
2025年10月6日修改，完整模型，带TEXTUAL ARCHOR, DYNAMIC GATE ROUTING
不带ANCHOR GUIDED DECONFUSION
【11月9日重构】集成DeepME训练策略：
- 训练时：专家专业化（各学各的）
- 预测时：门网络智能路由（不知道类别，但知道"像什么"）
2025年11月12日，新增：专家激活控制接口
"""

class TADEN(nn.Module):
           
    def __init__(self, num_classes, 
                 clip_model_name="openai/clip-vit-base-patch32",
                 vision_encoder_name="senet154",
                 text_embeddings_path=None, 
                 class_names_file=None, 
                 use_moe=True, 
                 finetune_vison_encoder=False, 
                 finetune_text_encoder=False,
                 use_cuda=True,
                 task_group_file=None,
                 top_k=2,
                 rank=0):
        super(TADEN, self).__init__()
        
        # 设置GPU或CPU
        self.device = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")
        self.num_classes = num_classes
        
        self.rank = 0
        # 【11月9日新增】训练阶段控制
        self.training_phase = "joint"  # "joint", "expert_only", "gate_only"
        
        # 任务分组信息
        self.task_group_file = task_group_file
        self.task_groups = None
        if use_moe == True:
            self.load_task_groups()
        
        # Initialize Vision Encoder
        if vision_encoder_name == "senet154":
            self.image_encoder = timm.create_model(vision_encoder_name, num_classes=101, pretrained=False)
            # checkpoint = torch.load('./checkpoints/senet154_food101_best.pth', map_location='cuda')
            # self.image_encoder.load_state_dict(checkpoint['model_state_dict'])

        elif vision_encoder_name == "resnet50":
            self.image_encoder = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        elif vision_encoder_name == "openai/clip-rn101":
            self.image_encoder = CLIPVisionModel.from_pretrained(clip_model_name)
        else:
            print("Vision Encoder not support!")
            return
    
        # 图像编码器参数冻结或打开
        if finetune_vison_encoder == True:
            self.finetune_vison_encoder = True
            for param in self.image_encoder.parameters():
                param.requires_grad = True
        else:
            finetune_vison_encoder = False
            for param in self.image_encoder.parameters():
                param.requires_grad = False

        # 移除ResNet的最后两层
        self.image_encoder = nn.Sequential(*list(self.image_encoder.children())[:-2])
        
        # 获取ResNet中间层的输出
        self.resnet_blocks = nn.ModuleList([
            nn.Sequential(*list(self.image_encoder.children())[:5]),
            nn.Sequential(*list(self.image_encoder.children())[5]),
            nn.Sequential(*list(self.image_encoder.children())[6]),
            nn.Sequential(*list(self.image_encoder.children())[7])
        ])
        
        # 初始化CLIP
        self.clip_model = CLIPModel.from_pretrained(clip_model_name)
        self.text_encoder = self.clip_model.text_model
        self.tokenizer = CLIPTokenizer.from_pretrained("/home/root-user/.cache/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")

        # 文本编码器参数冻结
        if finetune_text_encoder == False:
            self.finetune_text_encoder = False
            for param in self.clip_model.parameters():
                param.requires_grad = False
            for param in self.text_encoder.parameters():
                param.requires_grad = False
        else:
            self.finetune_text_encoder = True
            for param in self.clip_model.parameters():
                param.requires_grad = True
            for param in self.text_encoder.parameters():
                param.requires_grad = True
        
        # 视觉和文本特征维度设置
        self.embedding_dim = 512

        # MOE模块 - 【11月9日修改】传递任务分组文件
        if use_moe == True:
            self.use_moe = True
            self.moe = MOE(num_experts=4, 
                          visual_dim=self.embedding_dim, 
                          text_dim=self.embedding_dim, 
                          num_classes=num_classes,
                          task_group_file=task_group_file,
                          top_k=top_k,
                          rank=rank)
        else:
            self.use_moe = False
            self.moe = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(2048, self.embedding_dim)
            )

        self.num_experts = self.moe.num_experts

        # 将模型移动到设备
        self.to(self.device)
        
        # 从文件加载类别文本特征
        self.load_text_embeddings(text_embeddings_path, class_names_file)
        
        # 打印任务分组信息
        self.print_task_group_info()

    def set_training_phase(self, phase):
        """
        【11月9日新增】设置训练阶段
        phase: "joint" - 联合训练, "expert_only" - 仅训练专家, "gate_only" - 仅训练门网络
        """
        self.training_phase = phase
        if self.use_moe:
            self.moe.set_training_mode(phase)

        if self.rank == 0:
            print(f"设置训练阶段为: {phase}")

    def set_expert_activation(self, task_group_id=None):
        """
        【11月9日新增】设置专家激活状态
        task_group_id: 如果为None，激活所有专家；否则只激活指定任务组对应的专家
        """
        if self.use_moe and hasattr(self.moe, 'set_expert_activation'):
            self.moe.set_expert_activation(task_group_id)
            if self.rank == 0:
                print(f"设置专家激活状态: {'所有专家' if task_group_id is None else f'任务组{task_group_id}'}")

    def load_task_groups(self):
        """
        【新增】加载任务分组信息
        """
        if self.task_group_file is None:
            if self.rank == 0:
                print("未提供任务分组文件，使用默认MoE配置")
            return
            
        try:
            with open(self.task_group_file, 'rb') as f:
                self.task_groups = pickle.load(f)
            if self.rank == 0:
                print(f"✅ 成功加载任务分组: {len(self.task_groups)}个任务组")
            
            # 打印分组统计信息
            total_classes = 0
            for group_name, classes in self.task_groups.items():
                if self.rank == 0:
                    print(f"   {group_name}: {len(classes)}个类别")
                total_classes += len(classes)
                
            # 检查类别覆盖
            if total_classes != self.num_classes:
                if self.rank == 0:
                    print(f"⚠️ 警告: 分组类别数({total_classes})与总类别数({self.num_classes})不匹配")
                
        except Exception as e:
            if self.rank == 0:
                print(f"❌ 加载任务分组失败: {e}")

    def print_task_group_info(self):
        """
        【11月9日新增】打印任务分组和专家配置信息
        """
        if self.use_moe and hasattr(self.moe, 'get_expert_analysis'):
            expert_analysis = self.moe.get_expert_analysis()
            if self.rank == 0:
                print("\n" + "="*60)
                print("专家专业化配置分析")
                print("="*60)
                print(f"训练阶段: {self.training_phase}")
                print(f"专家数量: {expert_analysis['expert_count']}")
                print(f"任务组加载: {expert_analysis['task_groups_loaded']}")
                print("-" * 60)
            
            for expert_info in expert_analysis['expert_info']:
                if self.rank == 0:
                    print(f"{expert_info['name']} (专家{expert_info['expert_id']}):")
                    print(f"  专注领域: {expert_info['focus']}")
                    print(f"  使用率: {expert_info['usage']:.4f}")
                    if expert_info['num_classes_in_group'] > 0:
                        print(f"  负责任务组: {expert_info['assigned_groups']}")
                        print(f"  组内类别数: {expert_info['num_classes_in_group']}")
                        print(f"  示例类别: {expert_info['group_classes']}")
                    print()
        
    def forward(self, images):
        device = self.device
        images = images.to(device)

        # 确保 zt 在当前设备
        if hasattr(self, 'zt'):
            self.zt = self.zt.to(device)
        
        features = []
        x = images
        for i, block in enumerate(self.resnet_blocks):
            x = block(x)
            features.append(x)        
        c2, c3, c4, c5 = features
        
        # 初始化默认值
        reg_loss = torch.tensor(0.0, device=device)
        reg_components = {}
        g = None

        if self.use_moe == True:
            # 【11月9日修改】接收新的返回值
            zv, g, reg_loss, reg_components = self.moe(c2, c3, c4, c5, self.zt)
        else:
            zv = self.moe(c5)

        self.zt = self.zt.to(zv.device)    

        logits_raw = torch.matmul(zv, self.zt.t())
        

        return {
            "zv": zv,
            "zt": self.zt,
            "logits_raw": logits_raw,
            # 添加MOE相关的返回值
            "moe_gating_weights": g,
            "moe_reg_loss": reg_loss,
            "moe_reg_components": reg_components
        }
    
    """
    以下是与加载类别文本描述相关的函数，一般无需改动
    """
    def load_text_embeddings(self, text_embeddings_path, class_names_file=None):
        """
        从.pkl文件加载文本嵌入，并按照类别文件顺序对齐
        """
        if text_embeddings_path is None:
            raise ValueError("必须提供文本嵌入文件路径")
        
        if not text_embeddings_path.endswith('.pkl'):
            raise ValueError("只支持.pkl格式的文本嵌入文件")
        if self.rank == 0:
            print(f"从文件加载文本嵌入: {text_embeddings_path}")
        
        # 1. 读取类别名称文件
        class_names = self._read_class_names(class_names_file)
        if self.rank == 0:
            print(f"加载类别名称: {len(class_names)}个类别")
        
        try:
            # 2. 加载.pkl文件
            with open(text_embeddings_path, 'rb') as f:
                embeddings_dict = pickle.load(f)
            
            # 3. 按类别名称顺序提取嵌入向量
            embeddings_list = self._extract_embeddings_by_class_names(embeddings_dict, class_names)
            
            # 4. 转换为tensor并检查维度
            self.zt = torch.tensor(np.array(embeddings_list), dtype=torch.float32)
            self.zt = self.zt.to(self.device)
            
            # 5. 验证嵌入维度
            self._validate_embedding_dimensions()
            if self.rank == 0:
                print(f"✅ 成功加载文本嵌入，形状: {self.zt.shape}")
            
            # 6. 保存类别名称供后续使用
            self.class_names = class_names
            
        except Exception as e:
            if self.rank == 0:
                print(f"❌ 加载文本嵌入失败: {e}")
            raise

    def _read_class_names(self, class_names_file):
        """读取类别名称文件"""
        if class_names_file is None:
            raise ValueError("必须提供类别名称文件路径")
        
        try:
            with open(class_names_file, 'r', encoding='utf-8') as f:
                class_names = [line.strip() for line in f.readlines() if line.strip()]
            
            if len(class_names) != self.num_classes:
                if self.rank == 0:
                    print(f"⚠️ 警告: 类别文件中的类别数({len(class_names)})与模型类别数({self.num_classes})不匹配")
            
            return class_names
        except Exception as e:
            if self.rank == 0:
                print(f"❌ 读取类别名称文件失败: {e}")
            raise

    def _extract_embeddings_by_class_names(self, embeddings_dict, class_names):
        """按照类别名称顺序从字典中提取嵌入向量"""
        embeddings_list = []
        missing_classes = []
        used_keys = set()
        
        for i, class_name in enumerate(class_names):
            embedding_found = False
            
            # 尝试多种可能的键格式
            possible_keys = self._generate_possible_keys(class_name, i)
            
            for key in possible_keys:
                if key in embeddings_dict and key not in used_keys:
                    embedding = embeddings_dict[key]
                    
                    if isinstance(embedding, (list, np.ndarray)) and len(embedding) > 0:
                        embeddings_list.append(embedding)
                        used_keys.add(key)
                        embedding_found = True
                        break
                                 
            if not embedding_found:
                if self.rank == 0:
                    print(f"⚠️ 警告: 未找到类别 '{class_name}' 的嵌入")
                missing_classes.append(class_name)
                
                # 使用零向量作为占位符
                if embeddings_list:
                    placeholder = np.zeros_like(embeddings_list[0])
                else:
                    placeholder = np.zeros(512)
                
                embeddings_list.append(placeholder)
        
        # 报告缺失情况
        if missing_classes:
            if self.rank == 0:
                print(f"❌ 未找到嵌入的类别数: {len(missing_classes)}")
                if len(missing_classes) <= 10:
                    print(f"缺失类别: {missing_classes}")
        else:
            if self.rank == 0:
                print("✅ 所有类别的嵌入都已找到")
        
        return embeddings_list

    def _generate_possible_keys(self, class_name, index):
        """生成可能的键格式列表"""
        return [
            class_name,
            class_name.lower(),
            class_name.replace('_', ' '),
            class_name.replace('_', ''),
            class_name.replace(' ', '_'),
            str(index),
            f"class_{index}",
            f"category_{index}",
            class_name.replace('/', '_').replace('\\', '_'),
        ]

    def _validate_embedding_dimensions(self):
        """验证嵌入向量维度"""
        if len(self.zt.shape) != 2:
            raise ValueError(f"嵌入向量应该是2维矩阵，但得到形状: {self.zt.shape}")
        
        if self.zt.shape[0] != self.num_classes:
            if self.rank == 0:
                print(f"⚠️ 警告: 嵌入数量({self.zt.shape[0]})与模型类别数({self.num_classes})不匹配")
            
            # 自动调整维度
            if self.zt.shape[0] < self.num_classes:
                repeat_count = self.num_classes - self.zt.shape[0]
                last_embedding = self.zt[-1:].repeat(repeat_count, 1)
                self.zt = torch.cat([self.zt, last_embedding], dim=0)
                if self.rank == 0:
                    print(f"  已重复最后一个嵌入 {repeat_count} 次")
            else:
                self.zt = self.zt[:self.num_classes]
                if self.rank == 0:
                    print(f"  已截取前 {self.num_classes} 个嵌入")
        
        # 检查嵌入值范围
        embedding_norm = torch.norm(self.zt, dim=1).mean().item()
        
        if embedding_norm < 0.1 or embedding_norm > 10.0:
            print("⚠️ 警告: 嵌入向量模长异常，可能需要进行归一化")