import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random
import pickle
import numpy as np

from config import PathConfig, TrainingConfig

"""
【11月9日重大重构】基于DeepME论文的混合专家系统
核心改进：
- 训练时：专家专业化（各学各的）
- 预测时：门网络智能路由（不知道类别，但知道"像什么"）
2025年11月12日，新增：专家激活控制机制，实现真正的任务组数据路由
2025年11月29日，修正：ContentAwareGateNetwork 支持视觉-文本联合门控
"""
class TaskGroupExpert(nn.Module):
    """
    【新增】通用任务组专家网络
    所有专家共享相同的网络结构，但参数独立
    输入：C2, C3, C4, C5多尺度特征
    输出：512维特征向量
    """
    def __init__(self, expert_id, hidden_dim=512, rank=0):
        super(TaskGroupExpert, self).__init__()
        self.expert_id = expert_id
        self.hidden_dim = hidden_dim
        
        # 多尺度特征融合网络
        self.multi_scale_fusion = MultiScaleFusionNet(hidden_dim)
        
        # 专家特定的处理网络
        self.expert_specific_net = ExpertSpecificNet(hidden_dim, expert_id)
        if rank == 0:
            print(f"初始化专家 {expert_id}, 隐藏维度: {hidden_dim}")
    
    def forward(self, c2, c3, c4, c5):
        """
        输入多尺度特征，输出专家特定特征
        """
        # 多尺度特征融合
        fused_features = self.multi_scale_fusion(c2, c3, c4, c5)
        
        # 专家特定处理
        expert_output = self.expert_specific_net(fused_features)
        
        return expert_output

class MultiScaleFusionNet(nn.Module):
    """
    【新增】多尺度特征融合网络
    将C2-C5特征融合为统一的表示
    """
    def __init__(self, hidden_dim=512):
        super(MultiScaleFusionNet, self).__init__()
        self.hidden_dim = hidden_dim
        
        # C2特征处理 (256通道)
        self.c2_processor = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Conv2d(256, hidden_dim // 4, 3, padding=1),
            nn.BatchNorm2d(hidden_dim // 4),
            nn.ReLU(inplace=True)
        )
        
        # C3特征处理 (512通道)  
        self.c3_processor = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Conv2d(512, hidden_dim // 4, 3, padding=1),
            nn.BatchNorm2d(hidden_dim // 4),
            nn.ReLU(inplace=True)
        )
        
        # C4特征处理 (1024通道)
        self.c4_processor = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Conv2d(1024, hidden_dim // 4, 3, padding=1),
            nn.BatchNorm2d(hidden_dim // 4),
            nn.ReLU(inplace=True)
        )
        
        # C5特征处理 (2048通道)
        self.c5_processor = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Conv2d(2048, hidden_dim // 4, 3, padding=1),
            nn.BatchNorm2d(hidden_dim // 4),
            nn.ReLU(inplace=True)
        )
        
        # 特征融合
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )
    
    def forward(self, c2, c3, c4, c5):
        # 处理各尺度特征
        c2_processed = self.c2_processor(c2)  # [B, hidden_dim//4, 7, 7]
        c3_processed = self.c3_processor(c3)  # [B, hidden_dim//4, 7, 7]
        c4_processed = self.c4_processor(c4)  # [B, hidden_dim//4, 7, 7]
        c5_processed = self.c5_processor(c5)  # [B, hidden_dim//4, 7, 7]
        
        # 拼接多尺度特征
        fused = torch.cat([c2_processed, c3_processed, c4_processed, c5_processed], dim=1)
        
        # 融合特征
        output = self.feature_fusion(fused)
        
        return output

class ExpertSpecificNet(nn.Module):
    """
    【新增】专家特定处理网络
    每个专家有独立的参数，学习不同的特征变换
    """
    def __init__(self, hidden_dim, expert_id):
        super(ExpertSpecificNet, self).__init__()
        self.expert_id = expert_id
        
        # # 专家特定的变换网络
        # self.expert_transform = nn.Sequential(
        #     nn.Linear(hidden_dim, hidden_dim),
        #     nn.BatchNorm1d(hidden_dim),
        #     nn.ReLU(inplace=True),
        #     nn.Dropout(0.3),
        #     nn.Linear(hidden_dim, hidden_dim // 2),
        #     nn.ReLU(inplace=True),
        #     nn.Dropout(0.2),
        #     nn.Linear(hidden_dim // 2, hidden_dim),
        #     nn.BatchNorm1d(hidden_dim),
        #     nn.Dropout(0.1)
        # )

        # 【2026年1月5日修改】简化专家网络结构
        self.expert_transform = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.1)
        )
    
    def forward(self, x):
        # 专家特定变换
        transformed = self.expert_transform(x)
        # 残差连接
        output = x + transformed
        
        return output

# 【2026年1月8日】新增新的门网络类
class EnhancedGateNetwork(nn.Module):
    """
    【2026年1月8日重构】增强版多模态门网络
    特点：
    1. 深度多模态融合网络
    2. 多头注意力机制
    3. 自适应温度参数
    4. 路由稳定性控制
    """
    def __init__(self, visual_dim, text_dim, num_experts, 
                 hidden_dim=768, num_heads=8, dropout=0.1, rank=0):
        super(EnhancedGateNetwork, self).__init__()
        
        self.num_experts = num_experts
        self.visual_dim = visual_dim
        self.text_dim = text_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.rank = rank
        self.training = False
        
        # 【1】视觉特征深度编码器
        self.visual_encoder = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout // 2)
        )
        
        # 【2】文本锚点深度编码器
        self.text_encoder = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout // 2)
        )
        
        # 【3】多模态融合层 - 使用多头注意力
        self.cross_modal_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 【4】门控融合层
        self.gate_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        
        # 【5】路由决策层
        self.routing_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout // 2),
            nn.Linear(hidden_dim // 2, num_experts)
        )
        
        # 【6】自适应温度参数（可学习）
        self.log_temperature = nn.Parameter(torch.tensor(0.0))
        
        # 【7】专家偏好学习（每个专家的偏置）
        self.expert_bias = nn.Parameter(torch.zeros(num_experts))
        
        # 【8】路由稳定性控制
        self.routing_stability = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # 初始化
        self._initialize_weights()
        
        if rank == 0:
            print(f"[INFO] 初始化增强版门网络:")
            print(f"  视觉维度: {visual_dim} -> {hidden_dim}")
            print(f"  文本维度: {text_dim} -> {hidden_dim}")
            print(f"  专家数量: {num_experts}")
            print(f"  注意力头: {num_heads}")
            print(f"  初始温度: {torch.exp(self.log_temperature).item():.4f}")
    
    def _initialize_weights(self):
        """精心设计的权重初始化"""
        for module in [self.visual_encoder, self.text_encoder, 
                      self.gate_fusion, self.routing_head]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    # Xavier初始化
                    nn.init.xavier_uniform_(layer.weight, gain=0.1)
                    nn.init.constant_(layer.bias, 0.0)
        
        # 注意力层的特殊初始化
        for name, param in self.cross_modal_attention.named_parameters():
            if 'weight' in name:
                if param.dim() > 1:
                    nn.init.xavier_uniform_(param, gain=0.1)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
        
        # 专家偏置初始化为均匀分布
        nn.init.constant_(self.expert_bias, 1.0 / self.num_experts)
    
    def forward(self, visual_features, text_anchors):
        """
        前向传播
        Args:
            visual_features: [B, visual_dim]
            text_anchors: [E, text_dim] 或 [B, E, text_dim]
        Returns:
            gate_weights: [B, E] - 路由权重
            routing_confidence: [B] - 路由置信度
        """
        batch_size = visual_features.size(0)
        
        # 1. 编码视觉特征
        v_encoded = self.visual_encoder(visual_features)  # [B, D]
        
        # 2. 编码文本锚点
        if text_anchors.dim() == 2:  # [E, D]
            t_encoded = self.text_encoder(text_anchors)  # [E, D]
            t_encoded = t_encoded.unsqueeze(0).expand(batch_size, -1, -1)  # [B, E, D]
        else:  # [B, E, D]
            t_encoded = self.text_encoder(text_anchors.view(-1, self.text_dim))
            t_encoded = t_encoded.view(batch_size, self.num_experts, self.hidden_dim)
        
        # 3. 多模态注意力融合
        v_encoded_expanded = v_encoded.unsqueeze(1)  # [B, 1, D]
        
        # 交叉注意力：视觉查询，文本键值
        attended, attention_weights = self.cross_modal_attention(
            query=v_encoded_expanded,
            key=t_encoded,
            value=t_encoded,
            need_weights=True
        )  # attended: [B, 1, D]
        
        attended = attended.squeeze(1)  # [B, D]
        
        # 4. 门控融合
        combined = torch.cat([v_encoded, attended], dim=1)  # [B, 2D]
        fused = self.gate_fusion(combined)  # [B, D]
        
        # 5. 路由决策
        logits = self.routing_head(fused)  # [B, E]
        
        # 6. 添加专家偏置（鼓励专家专业化）
        logits = logits + self.expert_bias.unsqueeze(0)
        
        # 7. 自适应温度缩放
        temperature = torch.exp(self.log_temperature).clamp(min=0.1, max=5.0)
        logits = logits / temperature
        
        # 8. 路由稳定性控制
        routing_confidence = self.routing_stability(fused)  # [B, 1]
        
        # 9. 计算路由权重（带稳定性调节）
        gate_weights = F.softmax(logits, dim=1)
        
        # 【关键】防止过度自信，保持探索性
        epsilon = 0.1 * (1.0 - routing_confidence.squeeze(1))
        gate_weights = (1.0 - epsilon.unsqueeze(1)) * gate_weights + \
                      epsilon.unsqueeze(1) * (1.0 / self.num_experts)
        
        # 10. 调试信息
        if self.rank == 0 and self.training:
            with torch.no_grad():
                routing_stats = self._compute_routing_stats(gate_weights, attention_weights)
                self._log_routing_stats(routing_stats)
        
        return gate_weights, routing_confidence.squeeze(1)
    
    def _compute_routing_stats(self, gate_weights, attention_weights):
        """计算路由统计信息"""
        batch_size = gate_weights.size(0)
        
        # 专家使用率
        expert_usage = gate_weights.mean(dim=0)  # [E]
        
        # 路由熵（衡量不确定性）
        entropy = -torch.sum(gate_weights * torch.log(gate_weights + 1e-8), dim=1)  # [B]
        avg_entropy = entropy.mean().item()
        
        # 最大权重分布
        max_weights, max_indices = torch.max(gate_weights, dim=1)
        max_weight_stats = {
            'mean': max_weights.mean().item(),
            'std': max_weights.std().item(),
            'min': max_weights.min().item(),
            'max': max_weights.max().item()
        }
        
        # 注意力分布
        if attention_weights is not None:
            attention_stats = {
                'mean': attention_weights.mean().item(),
                'std': attention_weights.std().item()
            }
        else:
            attention_stats = None
        
        return {
            'expert_usage': expert_usage,
            'avg_entropy': avg_entropy,
            'max_weight_stats': max_weight_stats,
            'attention_stats': attention_stats,
            'temperature': torch.exp(self.log_temperature).item()
        }
    
    def _log_routing_stats(self, stats):
        """记录路由统计信息"""
        if not self.training:
            return
        
        print(f"\n[门网络统计]")
        print(f"  温度: {stats['temperature']:.4f}")
        print(f"  平均路由熵: {stats['avg_entropy']:.4f}")
        print(f"  最大权重: {stats['max_weight_stats']['mean']:.4f} ± {stats['max_weight_stats']['std']:.4f}")
        
        # 打印前3个专家的使用率
        expert_usage = stats['expert_usage'].cpu().numpy()
        top_experts = np.argsort(expert_usage)[-3:][::-1]
        print(f"  专家使用率 (Top 3):")
        for i, expert_idx in enumerate(top_experts):
            print(f"    专家 {expert_idx}: {expert_usage[expert_idx]:.4f}")
        
        if stats['attention_stats']:
            print(f"  注意力均值: {stats['attention_stats']['mean']:.4f}")

    def train(self, mode=True):
        """设置训练模式"""
        super().train(mode)
        self.training = mode
        return self

class GroupMoE(nn.Module):
    """
    【11月9日重大重构】基于DeepME论文的混合专家系统
    核心改进：
    - 训练时：专家专业化（各学各的）
    - 预测时：门网络智能路由（不知道类别，但知道"像什么"）
    - 新增：专家激活控制机制
    - 修正：视觉-文本联合门控
    【2025年12月29日】新增Top-K专家路由选择
    """
    def __init__(self, num_groups=8, visual_dim=512, text_dim=512, num_classes=101, 
                 task_group_file=None, top_k=2, rank=0, gate_hidden_dim=768, gate_num_heads=8):
        super(GroupMoE, self).__init__()
        self.num_groups = num_groups
        self.num_experts = num_groups
        self.visual_dim = visual_dim
        self.text_dim = text_dim
        self.num_classes = num_classes
        self.rank = rank
        self.force_uniform_routing = False
        self.top_k = top_k  # 【新增】Top-K参数，选择前K个专家
    
        # 加载任务分组信息
        self.task_groups, group_anchors = self._load_task_groups(task_group_file, text_dim)
        if group_anchors is not None:
            self.register_buffer('group_anchors', group_anchors)
        else:
            self.group_anchors = None

        # 全局视觉特征提取（用于路由）
        self.global_feature_extractor = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(2048, visual_dim)
        )
        
        # 使用增强版门网络替换原有门网络
        self.gating_network = EnhancedGateNetwork(
            visual_dim=visual_dim,
            text_dim=text_dim,
            num_experts=self.num_experts,
            hidden_dim=gate_hidden_dim,
            num_heads=gate_num_heads,
            dropout=0.1,
            rank=rank
        )
        
        # 创建任务组专家
        self.experts = nn.ModuleList([
            TaskGroupExpert(expert_id=i, hidden_dim=visual_dim, rank=rank) 
            for i in range(self.num_experts)
        ])

        if self.rank == 0:
            print(f"创建了 {len(self.experts)} 个任务组专家")
        
        # 专家输出融合
        self.fusion_network = nn.Sequential(
            nn.Linear(visual_dim * self.num_experts, visual_dim * 2),
            nn.BatchNorm1d(visual_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(visual_dim * 2, visual_dim),
            nn.BatchNorm1d(visual_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )
        
        # 专家使用统计
        self.expert_usage = torch.zeros(self.num_experts)
        self.forward_count = 0
        
        # 【11月9日新增】训练模式标志
        self.training_mode = "joint"  # "joint", "expert_only", "gate_only"
        
        # 【11月9日新增】任务组到专家的映射
        self.task_group_to_expert = self._create_task_group_mapping()
        
        # 【12月24日新增】专家激活控制 - 修改：初始化为全激活
        if self.num_experts > 0:
            self.register_buffer('expert_activation_mask', torch.ones(self.num_experts, dtype=torch.bool))
        else:
            self.register_buffer('expert_activation_mask', None)
        
        # 【新增】设备跟踪
        self._device = None

        # 【2026年1月8日新增】路由历史记录（用于分析）
        self.register_buffer('routing_history', torch.zeros(num_groups, num_groups))
        self.routing_performance = {
            'correct': torch.zeros(num_groups),
            'total': torch.zeros(num_groups)
        }
    
    def _create_task_group_mapping(self):
        """创建任务组到专家的映射"""
        mapping = {}
        if self.task_groups is not None:
            # 处理字典形式的任务组（如 {'group_0': [...], 'group_1': [...]}）
            if isinstance(self.task_groups, dict):
                for i, (group_key, _) in enumerate(self.task_groups.items()):
                    # 支持各种键类型
                    mapping[group_key] = i  # 原始键
                    mapping[str(group_key)] = i  # 字符串形式
                    if isinstance(group_key, str) and group_key.startswith('group_'):
                        # 提取数字部分
                        try:
                            num_part = int(group_key.replace('group_', ''))
                            mapping[num_part] = i
                        except ValueError:
                            pass
                    # 也支持从任务组名称直接映射
                    if isinstance(group_key, str) and group_key in self.task_groups:
                        mapping[group_key] = i
                    mapping[i] = i  # 整数索引
            else:
                # 处理列表形式的任务组
                for i in range(len(self.task_groups)):
                    mapping[str(i)] = i
                    mapping[i] = i
                    mapping[f'group_{i}'] = i
        else:
            # 如果没有任务组，默认映射
            for i in range(self.num_experts):
                mapping[str(i)] = i
                mapping[i] = i
                mapping[f'group_{i}'] = i
        
        if self.rank == 0:
            print(f"[DEBUG] 任务组到专家映射: {mapping}")
        
        return mapping
    
    def _get_device(self):
        """获取模型所在的设备"""
        if self._device is None:
            # 通过检查参数来确定设备
            for param in self.parameters():
                self._device = param.device
                break
        return self._device
      
    def _load_task_groups(self, task_group_file, text_dim):
    
        if task_group_file is None:
            if self.rank == 0:
                print("警告: 未提供任务分组文件，使用默认专家数量")
            return None, None
            
        try:
            with open(task_group_file, 'rb') as f:
                task_group_data = pickle.load(f)
            if self.rank == 0:
                print(f"成功加载任务分组文件，数据类型: {type(task_group_data)}")
            
            # 任务分组应为dict格式
            if isinstance(task_group_data, dict):
                if self.rank == 0:
                    print(f"字典键: {list(task_group_data.keys())}")
                
                valid_task_groups = []
                for key, value in task_group_data.items():
                    if self.rank == 0:
                        print(f"处理键 '{key}': 类型 {type(value)}, 长度 {len(value) if hasattr(value, '__len__') else 'N/A'}")
                    
                    if isinstance(value, (list, tuple)) and len(value) > 0:
                        valid_items = []
                        for item in value:
                            if isinstance(item, (str, int)):
                                valid_items.append(item)
                            else:
                                if self.rank == 0:
                                    print(f"  警告: 跳过无效元素 {item} (类型: {type(item)})")
                        
                        if valid_items:
                            valid_task_groups.append(valid_items)
                            if self.rank == 0:
                                print(f"  任务组 '{key}': {len(valid_items)} 个有效元素")
                        else:
                            if self.rank == 0:
                                print(f"  警告: 任务组 '{key}' 没有有效元素，跳过")
                    else:
                        if self.rank == 0:
                            print(f"  警告: 任务组 '{key}' 格式无效，跳过")
            else:
                if self.rank == 0:
                    print(f"未知的任务分组格式: {type(task_group_data)}")
                return None, None
            
            if not valid_task_groups:
                if self.rank == 0:
                    print("错误: 没有有效的任务组")
                return None, None
            if self.rank == 0:
                print(f"有效任务组数量: {len(valid_task_groups)}")
            
            # 创建组锚点 
            # group_anchors = torch.randn(len(valid_task_groups), text_dim) * 0.1
            with open(PathConfig.TASK_GROUP_EMBEDDING, 'rb') as f:
                task_group_embedding = pickle.load(f)
            if self.rank == 0:
                print(f"成功加载任务分组嵌入特征文件，数据类型: {type(PathConfig.TASK_GROUP_EMBEDDING)}")
            
            lists = []
            for group_name, embedding in task_group_embedding.items():
                lists.append(embedding) 
            group_anchors = torch.tensor(lists)
            return valid_task_groups, group_anchors
            
        except Exception as e:
            if self.rank == 0:
                print(f"加载任务分组文件失败: {e}")
            import traceback
            traceback.print_exc()
            return None, None

    def compute_regularization_loss(self, g):
        
        if g is None or g.numel() == 0:
            return torch.tensor(0.0, device=self._get_device()), {}
        
        # 【关键修复】在expert_only阶段，不使用正则化项
        if self.training_mode == "expert_only":
            return torch.tensor(0.0, device=self._get_device()), {'entropy_loss': 0.0, 'balance_loss': 0.0,}
            # g = g.detach()
    

        if self.training_mode == "expert_only":
            # expert_only阶段：不使用正则化
            return torch.tensor(0.0, device=self._get_device()), {
                'entropy_loss': 0.0, 
                'balance_loss': 0.0,
                'specialization_loss': 0.0
            }
        elif self.training_mode == "gate_only":
            # 【新增】gate_only阶段：鼓励明确的决策（低熵），但不需要负载均衡
            entropy_loss = -torch.sum(g * torch.log(g + 1e-8), dim=1).mean()
            entropy_loss = torch.clamp(entropy_loss, min=0.0)
            
            # 【新增】鼓励专业化：对于每个样本，最大的门权重应该尽可能大
            max_weights, _ = torch.max(g, dim=1)
            specialization_loss = 1.0 - max_weights.mean()  # 鼓励接近1
            
            total_reg_loss = entropy_loss * 0.5 + specialization_loss * 0.5
            
            reg_components = {
                'entropy_loss': entropy_loss.item(),
                'balance_loss': 0.0,
                'specialization_loss': specialization_loss.item()
            }
            
            return total_reg_loss, reg_components
        else:  # joint training
            # 1. 路由熵正则化 - 鼓励明确的决策
            entropy_loss = -torch.sum(g * torch.log(g + 1e-8), dim=1).mean()
            entropy_loss = torch.clamp(entropy_loss, min=0.0)
            
            # 2. 负载均衡正则化 - 鼓励均匀使用专家
            expert_usage = g.mean(dim=0)  # [num_experts]
            target_usage = torch.ones_like(expert_usage) / self.num_experts
            balance_loss = F.mse_loss(expert_usage, target_usage)
            balance_loss = torch.clamp(balance_loss, min=0.0)
            
            
            total_reg_loss = entropy_loss * TrainingConfig.GAMMA + balance_loss * (1 - TrainingConfig.GAMMA) 
            
            # 更新专家使用统计
            self.expert_usage += g.mean(dim=0).detach().cpu()
            self.forward_count += 1

            reg_components = {
                'entropy_loss': entropy_loss.item(),
                'balance_loss': balance_loss.item(),
                'specialization_loss': 0.0
            }
            
            return total_reg_loss, reg_components
    
    def forward(self, c2, c3, c4, c5, text_features):
        """
        【修正】前向传播 - 支持视觉-文本联合门控
        """
        batch_size = c5.size(0)
        device = c5.device
        
        # 确保设备一致性
        if self._device is None:
            self._device = device
        
        # 提取全局视觉特征（用于路由）
        v = self.global_feature_extractor(c5)
        
        # 检查是否有文本锚点可用
        if self.group_anchors is None:
            raise ValueError("group_anchors 未加载，请检查 task_group_file")
        
        # 【2026年1月8日】使用视觉-文本联合门网络计算路由权重
        g, routing_confidence = self.gating_network(v, self.group_anchors)
            
        # 【新增】基于置信度的路由调整
        if self.training_mode == "gate_only":
            # 门网络训练阶段：使用原始权重
            pass  # 保持g不变
        else:
            # 其他阶段：根据置信度调整路由
            confidence_threshold = 0.7
            high_conf_mask = routing_confidence > confidence_threshold
            
            if high_conf_mask.any():
                # 高置信度样本：保持原路由
                # 低置信度样本：使用更均匀的路由
                uniform_weights = torch.ones_like(g) / self.num_experts
                g = torch.where(high_conf_mask.unsqueeze(1), g, uniform_weights)

        # 【2026年1月5日修改】在expert_only阶段，只有1个专家被激活，此时无需计算g
        if self.training_mode == "expert_only" and self.expert_activation_mask is not None:
            # In expert_only stage, g is like one-hot style
            g1 = self.expert_activation_mask.float()
            g = g1.unsqueeze(0).repeat(batch_size, 1)


        # 【2025年12月29日新增】Top-K专家选择
        if self.training_mode == "joint" and self.top_k > 0 and self.top_k < self.num_experts:
            # 获取每个样本的Top-K专家索引和权重
            topk_weights, topk_indices = torch.topk(g, self.top_k, dim=1)            
            # 【新增】创建稀疏权重矩阵
            sparse_g = torch.zeros_like(g)            
            # 对Top-K权重进行Softmax重新归一化
            topk_weights_renorm = F.softmax(topk_weights, dim=1)
            sparse_g = sparse_g.scatter(1, topk_indices, topk_weights_renorm)
            # 使用稀疏权重矩阵
            g = sparse_g        
            
        # 所有专家处理相同的输入特征
        expert_outputs = []

        for i, expert in enumerate(self.experts):
            # 【11月9日新增】如果专家被禁用，跳过计算
            if self.expert_activation_mask is not None and not self.expert_activation_mask[i]:
                # 创建零输出
                zero_output = torch.zeros(batch_size, self.visual_dim, device=device)
                weighted_output = zero_output
            else:
                # 所有专家接收相同的C2-C5输入
                expert_feature = expert(c2, c3, c4, c5)
                # 应用路由权重
                weight = g[:, i].unsqueeze(1)
                weighted_output = expert_feature * weight
            
            expert_outputs.append(weighted_output)


        # 融合专家输出
        combined_outputs = torch.cat(expert_outputs, dim=1)

        zv = self.fusion_network(combined_outputs)
        
        # 计算正则化损失
        reg_loss, reg_components = self.compute_regularization_loss(g)
        
        # 【新增】在训练模式下更新路由历史
        if self.training and hasattr(self, 'update_routing_history'):
            # 这里需要标签信息，但forward方法没有标签
            # 我们将在外部调用update_routing_history
            pass

        return zv, g, reg_loss, reg_components
    
    def get_expert_analysis(self):
        """
        【修复】获取专家分析信息 - 返回正确的数据结构
        """
        if self.forward_count > 0:
            expert_usage = self.expert_usage / self.forward_count
        else:
            expert_usage = torch.zeros(self.num_experts)
        
        # 创建专家信息列表
        expert_info = []
        for i in range(self.num_experts):
            expert_data = {
                'expert_id': i,
                'name': f'任务组专家_{i}',
                'focus': f'处理任务组_{i}的特定特征',
                'usage': expert_usage[i].item() if i < len(expert_usage) else 0.0
            }
            
            # 添加任务组信息
            if self.task_groups is not None and i < len(self.task_groups):
                expert_data['assigned_groups'] = [i]
                expert_data['group_classes'] = self.task_groups[i][:5]  # 前5个类别作为示例
                expert_data['num_classes_in_group'] = len(self.task_groups[i])
            else:
                expert_data['assigned_groups'] = [i]
                expert_data['group_classes'] = []
                expert_data['num_classes_in_group'] = 0
                
            expert_info.append(expert_data)
        
        analysis = {
            'expert_info': expert_info,
            'expert_usage_overall': expert_usage.tolist(),
            'expert_count': self.num_experts,
            'task_groups_loaded': self.task_groups is not None,
            'total_forward_count': self.forward_count,
            'training_mode': self.training_mode,
            'expert_activation_mask': self.expert_activation_mask.tolist() if self.expert_activation_mask is not None else None
        }
        
        return analysis
    
    def reset_expert_statistics(self):
        """
        【新增】重置专家统计信息
        """
        self.expert_usage = torch.zeros(self.num_experts)
        self.forward_count = 0

    def set_expert_activation(self, task_group_id=None):
        """
        【修改】设置专家激活状态
        task_group_id: 如果为None，激活所有专家；否则只激活指定任务组对应的专家
        """
        device = self._get_device()
        
        if task_group_id is None:
            # 激活所有专家
            self.expert_activation_mask = torch.ones(self.num_experts, dtype=torch.bool, device=device)
            # 解冻所有专家
            for expert in self.experts:
                for param in expert.parameters():
                    param.requires_grad = True
        else:
            # 只激活指定任务组对应的专家
            # 查找对应的专家ID
            if task_group_id in self.task_group_to_expert:
                expert_id = self.task_group_to_expert[task_group_id]
            else:
                # 尝试转换为字符串
                task_group_str = str(task_group_id)
                if task_group_str in self.task_group_to_expert:
                    expert_id = self.task_group_to_expert[task_group_str]
                else:
                    # 尝试从任务组名称中提取数字
                    if isinstance(task_group_id, str) and task_group_id.startswith('group_'):
                        try:
                            group_num = int(task_group_id.replace('group_', ''))
                            if 0 <= group_num < self.num_experts:
                                expert_id = group_num
                        except ValueError:
                            pass
            
            # 创建激活掩码
            mask = torch.zeros(self.num_experts, dtype=torch.bool, device=device)
            # if 0 <= expert_id < self.num_experts:
            if expert_id is not None and 0 <= expert_id < self.num_experts:
                mask[expert_id] = True
                self.expert_activation_mask = mask
                
                # 设置参数的可训练性
                for i, expert in enumerate(self.experts):
                    if i == expert_id:
                        # 当前专家可训练
                        for param in expert.parameters():
                            param.requires_grad = True
                    else:
                        # 其他专家冻结
                        for param in expert.parameters():
                            param.requires_grad = False
            else:
                if self.rank == 0:
                    print(f"[WARNING] 无法将任务组 '{task_group_id}' 映射到专家，保持所有专家激活")
                self.expert_activation_mask = torch.ones(self.num_experts, dtype=torch.bool, device=device)
                # 所有专家都保持可训练
                for expert in self.experts:
                    for param in expert.parameters():
                        param.requires_grad = True
        
        if self.rank == 0:
            active_experts = torch.sum(self.expert_activation_mask).item() if self.expert_activation_mask is not None else 0
            print(f"设置专家激活状态: 激活 {active_experts}/{self.num_experts} 个专家")

    def set_training_mode(self, mode):
        self.training_mode = mode
        if self.rank == 0:
            print(f"设置训练模式为: {mode}")
        
        # 【关键修复】获取设备
        device = self._get_device()
        
        # 根据模式冻结/解冻参数
        if mode == "expert_only":
            # 冻结门网络
            for param in self.gating_network.parameters():
                param.requires_grad = False
            # 专家网络根据激活掩码决定
            if self.expert_activation_mask is not None:
                for i, expert in enumerate(self.experts):
                    # 【关键修复】将张量转换为Python布尔值
                    is_active = bool(self.expert_activation_mask[i].item())
                    for param in expert.parameters():
                        param.requires_grad = is_active
            else:
                # 如果激活掩码未设置，解冻所有专家
                for expert in self.experts:
                    for param in expert.parameters():
                        param.requires_grad = True
            if self.rank == 0:
                print("冻结门网络，专家网络根据激活掩码设置")
                
        elif mode == "gate_only":
            # 冻结专家网络
            for expert in self.experts:
                for param in expert.parameters():
                    param.requires_grad = False
            # 解冻门网络
            for param in self.gating_network.parameters():
                param.requires_grad = True
            # 确保所有专家都激活（用于路由计算）
            self.expert_activation_mask = torch.ones(self.num_experts, dtype=torch.bool, device=device)
            if self.rank == 0:
                print("冻结专家网络，解冻门网络，激活所有专家")
                
        else:  # joint training
            # 解冻所有参数
            for param in self.parameters():
                param.requires_grad = True
            # 确保所有专家都激活
            self.expert_activation_mask = torch.ones(self.num_experts, dtype=torch.bool, device=device)
            if self.rank == 0:
                print("解冻所有参数，激活所有专家")

    def update_routing_history(self, images, labels, gate_weights):
        """
        更新路由历史记录
        用于分析门网络的决策模式
        """
        batch_size = images.size(0)
        
        # 获取每个样本的真实任务组（根据标签）
        for i in range(batch_size):
            label = labels[i].item()
            
            # 找到标签对应的任务组
            target_group = self._find_group_for_label(label)
            if target_group is None:
                continue
            
            # 找到门网络选择的专家
            chosen_expert = torch.argmax(gate_weights[i]).item()
            
            # 更新路由历史
            self.routing_history[target_group, chosen_expert] += 1
            
            # 更新性能统计
            if target_group == chosen_expert:
                self.routing_performance['correct'][target_group] += 1
            self.routing_performance['total'][target_group] += 1
    
    def _find_group_for_label(self, label):
        """
        根据标签找到对应的任务组
        """
        if self.task_groups is None:
            return None
        
        for group_id, classes in enumerate(self.task_groups):
            if label in classes:
                return group_id
        
        return None
    
    def get_routing_analysis(self):
        """
        获取路由分析报告
        """
        analysis = self.get_expert_analysis()
        
        # 添加路由历史分析
        routing_matrix = self.routing_history.cpu().numpy()
        
        # 计算路由准确率
        routing_accuracies = []
        for i in range(self.num_experts):
            if self.routing_performance['total'][i] > 0:
                accuracy = self.routing_performance['correct'][i] / self.routing_performance['total'][i]
                routing_accuracies.append(accuracy.item())
            else:
                routing_accuracies.append(0.0)
        
        analysis['routing_matrix'] = routing_matrix.tolist()
        analysis['routing_accuracies'] = routing_accuracies
        analysis['overall_routing_accuracy'] = np.mean(routing_accuracies) if routing_accuracies else 0.0
        
        return analysis
    
    def _compute_routing_consistency_loss(self, gate_weights, visual_features):
        """
        计算路由一致性损失
        鼓励相似的视觉特征产生相似的路由决策
        """
        if gate_weights.size(0) <= 1:
            return torch.tensor(0.0, device=gate_weights.device)
        
        # 计算视觉特征的相似度矩阵
        visual_similarity = F.cosine_similarity(
            visual_features.unsqueeze(1), 
            visual_features.unsqueeze(0), 
            dim=2
        )
        
        # 计算路由权重的相似度矩阵
        routing_similarity = F.cosine_similarity(
            gate_weights.unsqueeze(1), 
            gate_weights.unsqueeze(0), 
            dim=2
        )
        
        # 鼓励这两个相似度矩阵一致
        consistency_loss = F.mse_loss(routing_similarity, visual_similarity)
        
        return consistency_loss
    
class MOE(GroupMoE):
    """
    【修改】保持原MOE类名，继承自GroupMoE以保持兼容性
    """
    def __init__(self, num_experts=8, visual_dim=512, text_dim=512, num_classes=101, 
                 task_group_file=None,top_k=2,rank=0):
                 
        # 如果提供了任务分组文件，则从任务分组文件确定专家数量
        if task_group_file is not None:
            try:
                with open(task_group_file, 'rb') as f:
                    task_group_data = pickle.load(f)
                
                # 根据数据结构确定专家数量
                if isinstance(task_group_data, dict):
                    num_groups = len(task_group_data)
                elif isinstance(task_group_data, (list, tuple)):
                    num_groups = len(task_group_data)
                else:
                    num_groups = num_experts
                    if rank == 0:
                        print(f"警告: 未知的任务分组格式，使用默认专家数量: {num_groups}")
                if rank == 0:
                    print(f"从任务分组文件确定专家数量: {num_groups}")
            except Exception as e:
                if rank == 0:
                    print(f"读取任务分组文件失败: {e}，使用默认专家数量: {num_experts}")
                num_groups = num_experts
        else:
            num_groups = num_experts
        
       # 【2025-11-18修复】直接调用父类初始化
        super().__init__(
            num_groups=num_groups,
            visual_dim=visual_dim,
            text_dim=text_dim,
            num_classes=num_classes,
            task_group_file=task_group_file,
            top_k=top_k,
            rank=rank
        )
