import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================
# 1. 定义余弦相似度特征蒸馏损失函数
# ======================
class CosineSimilarityDistillation:
    """
    基于余弦相似度的特征蒸馏
    """

    def __init__(self, temperature=1.0):
        self.temperature = temperature

    def compute_loss(self, student_feature, teacher_feature):
        """
        计算余弦相似度蒸馏损失

        Args:
            student_feature: 学生网络特征 [batch_size, channels, height, width]
            teacher_feature: 教师网络特征 [batch_size, channels, height, width]

        Returns:
            蒸馏损失
        """
        teacher_feature = teacher_feature.detach()
        # 归一化特征
        student_norm = F.normalize(student_feature, p=2, dim=1)
        teacher_norm = F.normalize(teacher_feature, p=2, dim=1)

        # 计算余弦相似度
        cosine_sim = F.cosine_similarity(student_norm, teacher_norm, dim=1)

        # 使用温度系数调节
        cosine_sim = cosine_sim / self.temperature

        # 损失函数：最大化余弦相似度（最小化负的余弦相似度）
        loss = 1 - cosine_sim.mean()

        return loss


class AsymmetricLossMultiLabel(nn.Module):
    """
    多标签分类的ASL损失，包含标签权重支持
    """

    def __init__(self, gamma_neg=4, gamma_pos=2, clip=0.05, eps=1e-8,
                 reduction='mean', class_weights=None,HML=False,adaptive_weight=1.0):
        super(AsymmetricLossMultiLabel, self).__init__()
        # self.gamma_neg = gamma_neg
        # self.gamma_pos = gamma_pos
        self.gamma_neg = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))  # 负样本难度权重
        self.gamma_pos = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))  # 正样本难度权重


        self.clip = clip
        self.eps = eps
        self.reduction = reduction
        self.class_weights = class_weights
        self.HML = HML
        self.adaptive_weight = adaptive_weight

    def update_adaptive_weight(self, current_epoch):
        """
        动态更新自适应损失权重（训练中手动调用，每weight_decay_epoch衰减一次）
        Args:
            current_epoch: 当前训练epoch数
        """
        if current_epoch % 2 == 0:
            print("gamma_pos:", self.gamma_pos)
            print("gamma_neg:", self.gamma_neg)
        if current_epoch > 0 and current_epoch <26 and current_epoch % 5 == 0:
            self.adaptive_weight = self.adaptive_weight * 0.5
            print(f"Epoch {current_epoch}: 自适应损失权重衰减为 {self.adaptive_weight:.4f}")
        elif current_epoch > 26:
            self.adaptive_weight = 0.0
            print(f"Epoch {current_epoch}: 自适应损失权重衰减为 {self.adaptive_weight:.4f}")

    def forward(self, logits, targets,epoch=None):

        # 计算概率
        probs = torch.sigmoid(logits)

        # 正负样本权重
        pos_weight = torch.pow(1 - probs, self.gamma_pos)
        neg_weight = torch.pow(probs, self.gamma_neg)

        # 正样本损失
        pos_loss = targets * torch.log(probs.clamp(min=self.eps)) * pos_weight

        # 负样本损失（带裁剪）
        # neg_probs = probs.clamp(min=self.clip, max=1 - self.clip)
        neg_probs = probs
        neg_loss = (1 - targets) * torch.log(1 - neg_probs.clamp(min=self.eps)) * neg_weight

        # 组合损失
        loss = - (pos_loss + neg_loss)

        # 类别权重
        if self.class_weights is not None:
            weights = self.class_weights.to(loss.device)
            loss = loss * weights[None, :]

        # reduction
        if self.reduction == 'mean':
            asl_loss = loss.mean()
        elif self.reduction == 'sum':
            asl_loss = loss.sum()
        else:
            asl_loss = loss

        adaptive_loss = 0.0
        if self.HML:
            # 关键1：detach模型输出的logit（参考论文d_logit.detach()），避免干扰基础损失的梯度传播
            logit_detach = logits.detach()  # 切断模型特征/权重与自适应损失的梯度关联
            probs_detach = torch.sigmoid(logit_detach)  # 基于detach的logit计算概率

            # 关键2：计算依赖gamma的“自适应权重”（与基础损失的权重逻辑一致，确保gamma梯度传播）
            pos_weight_adpt = torch.pow(1 - probs_detach, self.gamma_pos)  # 依赖gamma_pos
            neg_weight_adpt = torch.pow(probs_detach, self.gamma_neg)  # 依赖gamma_neg

            # 关键3：计算正负样本的“加权梯度贡献”（gamma通过权重影响该值，进而影响adaptive_loss）
            pos_mask = (targets == 1).float()
            neg_mask = (targets == 0).float()

            # 论文核心逻辑：pos_grad = sum(1-p_i)，neg_grad = sum(p_i)，此处加入gamma加权增强关联
            pos_grad_adpt = (1 - probs_detach) * pos_weight_adpt * pos_mask  # 含gamma_pos
            neg_grad_adpt = probs_detach * neg_weight_adpt * neg_mask  # 含gamma_neg

            # 批次内累积梯度贡献
            total_pos_grad = pos_grad_adpt.sum()
            total_neg_grad = neg_grad_adpt.sum()

            # 关键4：自适应损失（与gamma强相关，梯度可反向传播到gamma）
            adaptive_loss = torch.abs(total_pos_grad - total_neg_grad) / targets.size(0)
            adaptive_loss = torch.clamp(adaptive_loss, max=2.0)
        # -------------------------- 第四步：总损失（ASL损失 + 自适应约束损失）--------------------------
        total_loss = asl_loss + self.adaptive_weight * adaptive_loss
        return total_loss

class DistillationLoss:
    def __init__(self, temperature=3.0, alpha=0.7, eps=1e-8):
        """
        Args:
            temperature: 蒸馏温度，用于软化概率分布
            alpha: 硬标签损失权重 vs 软标签损失权重
        """
        self.temperature = temperature
        self.alpha = alpha
        self.eps = eps
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')
        self.ce_loss = nn.CrossEntropyLoss()
        # self.asl_loss = AsymmetricLossMultiLabel(HML=True)

    def compute_loss(self, student_logits, teacher_logits, labels):
        """
        计算蒸馏损失

        Args:
            student_logits: 学生网络(ResNet)的原始输出
            teacher_logits: 教师网络(Net1D)的原始输出
            labels: 真实标签
        """
        # 软化概率分布
        teacher_logits = teacher_logits.detach()
        student_probs = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=1)

        # 软标签损失（知识蒸馏损失）
        soft_loss = self.kl_loss(student_probs, teacher_probs) * (self.temperature ** 2)

        # 硬标签损失（标准交叉熵损失）
        # hard_loss = self.ce_loss(student_logits, labels)

        # 总损失 = α * 软标签损失 + (1-α) * 硬标签损失
        # total_loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss

        return soft_loss

    def attn_loss(self, student_attn, teacher_attn):
        """
        计算蒸馏损失

        Args:
            student_logits: 学生网络(ResNet)的原始输出
            teacher_logits: 教师网络(Net1D)的原始输出
        """
        # 软化概率分布
        teacher_attn = teacher_attn.detch()
        teacher_soft = F.softmax(teacher_attn / self.temperature, dim=-1)
        student_soft = F.softmax(student_attn / self.temperature, dim=-1)
        # 软标签损失（知识蒸馏损失）
        soft_loss = self.kl_loss((student_soft + self.eps).log(), teacher_soft + self.eps) * (self.temperature ** 2)

        return soft_loss

    # 3.2 定义MSE蒸馏损失（可选混合硬标签交叉熵）
    def mse_loss(self, student_logits, teacher_logits, labels):
        teacher_logits = teacher_logits.detach()
        student_probs = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=1)
        # 2. MSE软标签损失：衡量学生软输出与教师软标签的差异
        mse_stu_loss = nn.functional.mse_loss(student_probs, teacher_probs)


        # 4. 混合损失：平衡软标签知识和真实标签知识
        total_loss = 0.3 * mse_stu_loss

        return total_loss