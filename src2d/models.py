"""四分支 2D U-Net + 特征修正 + 跨序列注意力自适应融合（A1–A5 共用装配）。

题目口径（2026-12-22 指导教师方向）：《基于自适应融合的多序列 MRI
图像分割方法设计与实现》。教师建议「先做特征修正，再通过注意力实现」，
并提到多尺度上下文 / 对抗融合较热门。本设计采纳特征修正 + 跨序列
注意力自适应融合 + 多尺度上下文，不采用对抗融合（判别器对抗训练
不稳定、调参成本高、毕设周期内风险大，见 docs/DECISIONS.md）。

结构：每序列独立编码分支，阶段通道 32/64/128/256，224x224 输入经
3 次下采样至 28x28（F4），瓶颈再下采样一级至 14x14、通道 256。
- 特征修正模块（每序列每尺度，融合前）：通道重标定
  （GAP -> MLP -> sigmoid，SE 风格）+ 空间重标定（1x1 conv -> sigmoid），
  先修正单序列特征再融合。
- 跨序列注意力自适应融合（F1–F4 多尺度）：每序列特征全局描述经
  共享 MLP 生成通道级注意力 logits，序列维 softmax 得融合权重。
- 多尺度上下文模块（瓶颈，ASPP 风格）：空洞卷积 dilation 1/2/4/8
  与 1x1 分支并行，拼接后 1x1 融合，轻量分支通道。

消融矩阵：
A1 单序列 FLAIR / A2 四序列直接拼接（基线）
A3 自适应融合（无特征修正、无多尺度上下文）
A4 完整模型（特征修正 + 自适应融合 + 多尺度上下文）
A5 特征修正 + 等权平均融合 + 多尺度上下文（与 A4 只差融合方式，
   验证注意力自适应加权的贡献）
A6 主模型（特征修正 + 自适应融合，无多尺度上下文、无等权平均）：
   2026-12-24 指导教师意见——等权平均与多尺度上下文叠加后效果
   无提升且复杂度增加，予以移除；主线定为先特征修正、再跨序列
   注意力融合。A4/A5 保留为已验证的历史消融，不再作主模型。
A7 优化版主模型（2026-12-29，2D 限定优化）：特征修正 + 通道级
跨序列注意力 + 空间级跨序列门控（逐像素序列权重），配合
Focal-Tversky 损失与强数据增强（见 configs2d/a7.yaml、train.py、
data.py）。动机：A3/A6 通道注意力权重近均匀、缺乏空间选择性，
ET 小目标 Dice 偏低；空间门控让不同位置选不同序列。
外部对比 B1 Attention U-Net / B2 UNet++ / B3 DeepLabv3+ 见
compare_models.py，build_model 按 variant 名统一分发。
输入 [B,4,H,W]，通道顺序 flair/t1/t1ce/t2，A1 只取第 0 通道。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock2d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class FeatureCorrection2d(nn.Module):
    """单序列特征修正：通道重标定 + 空间重标定，融合前先修正。

    通道重标定：GAP -> MLP（reduction=4）-> sigmoid，得到 [B,C,1,1]。
    空间重标定：1x1 conv -> sigmoid，得到 [B,1,H,W]。
    输出 x * 通道权重 * 空间权重，形状不变。
    """

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.channel_mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(hidden, channels),
        )
        self.spatial_conv = nn.Conv2d(channels, 1, 1)

    def forward(self, x):
        pooled = x.mean(dim=(2, 3))  # [B,C]
        channel_w = torch.sigmoid(self.channel_mlp(pooled))
        spatial_w = torch.sigmoid(self.spatial_conv(x))  # [B,1,H,W]
        return x * channel_w[:, :, None, None] * spatial_w


class EncoderBranch2d(nn.Module):
    """单条编码分支：4 阶段，阶段间步长 2 卷积下采样。返回各阶段特征。

    correct=True 时每阶段卷积块后接特征修正模块（每序列每尺度修正
    后再交给融合）；False 时为普通编码分支。
    """

    def __init__(self, in_ch, channels, correct=False):
        super().__init__()
        self.stages = nn.ModuleList()
        self.corrections = nn.ModuleList()
        self.downs = nn.ModuleList()
        prev = in_ch
        for i, ch in enumerate(channels):
            self.stages.append(ConvBlock2d(prev, ch))
            self.corrections.append(
                FeatureCorrection2d(ch) if correct else nn.Identity())
            if i < len(channels) - 1:
                self.downs.append(nn.Conv2d(ch, ch, 2, stride=2))
            prev = ch

    def forward(self, x):
        feats = []
        for i, stage in enumerate(self.stages):
            x = self.corrections[i](stage(x))
            feats.append(x)
            if i < len(self.stages) - 1:
                x = self.downs[i](x)
        return feats


class CrossSequenceAttentionFusion2d(nn.Module):
    """跨序列注意力自适应融合：通道级注意力权重加权求和。

    每序列特征做全局平均池化得到全局描述，经共享 MLP（各序列共用
    同一套参数）生成通道级注意力 logits，序列维 Softmax 得融合权重。
    输入 list of [B,C,H,W]（M 个序列同尺度特征）
    输出 融合特征 [B,C,H,W]、注意力权重 [B,M,C]（序列维和为 1）
    """

    def __init__(self, channels, num_sequences=4, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.shared_mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(hidden, channels),
        )
        self.num_sequences = num_sequences
        self.channels = channels

    def forward(self, feats):
        # 每序列全局描述 [B,M,C]，共享 MLP 逐序列生成 logits
        descriptors = torch.stack(
            [f.mean(dim=(2, 3)) for f in feats], dim=1)
        logits = self.shared_mlp(descriptors)  # [B,M,C]
        weights = F.softmax(logits, dim=1)
        stacked = torch.stack(feats, dim=1)  # [B,M,C,H,W]
        fused = (stacked * weights[:, :, :, None, None]).sum(dim=1)
        return fused, weights



class CrossSequenceSpatialGateFusion2d(nn.Module):
    """通道级注意力 + 空间级跨序列门控融合（A7）。

    通道支路同 CrossSequenceAttentionFusion2d；空间支路用共享 1x1
    卷积把每序列特征映射为逐像素 logits，序列维 softmax 得
    [B,M,1,H,W] 权重，逐像素加权求和。两支路以可学习标量
    alpha=sigmoid(gate) 凸组合，初始化 0.5。
    输出 融合特征、通道注意力权重 [B,M,C]（与旧接口一致）。
    """

    def __init__(self, channels, num_sequences=4, reduction=4):
        super().__init__()
        self.channel_fusion = CrossSequenceAttentionFusion2d(
            channels, num_sequences, reduction)
        self.spatial_conv = nn.Conv2d(channels, 1, 1)
        self.gate = nn.Parameter(torch.zeros(1))
        self.num_sequences = num_sequences
        self.channels = channels

    def forward(self, feats):
        fused_ch, weights = self.channel_fusion(feats)
        logits = torch.cat([self.spatial_conv(f) for f in feats], dim=1)
        spatial_w = F.softmax(logits, dim=1)  # [B,M,H,W]
        stacked = torch.stack(feats, dim=1)  # [B,M,C,H,W]
        fused_sp = (stacked * spatial_w[:, :, None]).sum(dim=1)
        alpha = torch.sigmoid(self.gate)
        return alpha * fused_ch + (1 - alpha) * fused_sp, weights


class MultiScaleContext2d(nn.Module):
    """多尺度上下文模块（ASPP 风格，瓶颈层）：扩大感受野聚合上下文。

    空洞卷积分支 dilation 1/2/4/8 与 1x1 分支并行，分支通道为
    bottleneck//4（轻量），拼接后 1x1 融合回 bottleneck 通道。
    输入输出均为 [B,bottleneck_ch,H,W]。
    """

    def __init__(self, channels, branch_ch=None, dilations=(1, 2, 4, 8)):
        super().__init__()
        branch_ch = branch_ch or max(channels // 4, 16)
        self.branch_ch = branch_ch
        self.branches = nn.ModuleList(
            [self._branch(channels, branch_ch, kernel=1, dilation=1)]
            + [self._branch(channels, branch_ch, kernel=3, dilation=d)
               for d in dilations])
        self.fuse = nn.Sequential(
            nn.Conv2d(branch_ch * len(self.branches), channels, 1,
                      bias=False),
            nn.InstanceNorm2d(channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    @staticmethod
    def _branch(in_ch, out_ch, kernel, dilation):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=dilation * (kernel // 2),
                      dilation=dilation, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.fuse(torch.cat([b(x) for b in self.branches], dim=1))


class Decoder2d(nn.Module):
    """瓶颈在 F4 之下再下采样一级（可选多尺度上下文），随后逐级
    上采样并与 F4->F1 跳跃连接拼接。"""

    def __init__(self, channels, bottleneck_ch, num_classes=4,
                 multi_scale_context=False):
        super().__init__()
        self.down = nn.Conv2d(channels[-1], bottleneck_ch, 2, stride=2)
        self.bottleneck = ConvBlock2d(bottleneck_ch, bottleneck_ch)
        self.context = (MultiScaleContext2d(bottleneck_ch)
                        if multi_scale_context else nn.Identity())
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()
        prev = bottleneck_ch
        for ch in reversed(channels):
            self.ups.append(nn.ConvTranspose2d(prev, ch, 2, stride=2))
            self.blocks.append(ConvBlock2d(ch * 2, ch))
            prev = ch
        self.head = nn.Conv2d(channels[0], num_classes, 1)

    def forward(self, bottleneck_in, skips):
        x = self.context(self.bottleneck(self.down(bottleneck_in)))
        for i, (up, block) in enumerate(zip(self.ups, self.blocks)):
            skip = skips[len(skips) - 1 - i]
            x = up(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear',
                                  align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        return self.head(x)


# 消融矩阵：variant -> (特征修正, 融合方式, 多尺度上下文)
# 融合方式：none 单编码器 / attention 跨序列注意力 / mean 等权平均
VARIANT_SPECS = {
    'a1': (False, 'none', False),
    'a2': (False, 'none', False),
    'a3': (False, 'attention', False),
    'a4': (True, 'attention', True),
    'a5': (True, 'mean', True),
    'a6': (True, 'attention', False),
    'a7': (True, 'attention_spatial', False),
}


class BraTSModel2d(nn.Module):
    def __init__(self, variant='a4', base_channels=32, bottleneck_ch=256,
                 num_classes=4, feature_correction=None, fusion=None,
                 multi_scale_context=None):
        super().__init__()
        assert variant in VARIANT_SPECS, variant
        self.variant = variant
        spec_corr, spec_fusion, spec_ctx = VARIANT_SPECS[variant]
        self.feature_correction = (spec_corr if feature_correction is None
                                   else feature_correction)
        self.fusion = spec_fusion if fusion is None else fusion
        self.multi_scale_context = (spec_ctx if multi_scale_context is None
                                    else multi_scale_context)
        assert self.fusion in ('none', 'attention', 'mean',
                               'attention_spatial'), self.fusion
        channels = [base_channels * (2 ** i) for i in range(4)]  # 32/64/128/256
        self.channels = channels
        if self.fusion == 'none':
            in_ch = 1 if variant == 'a1' else 4
            self.encoder = EncoderBranch2d(in_ch, channels)
            self.branches = None
            self.fusions = None
        else:
            self.encoder = None
            self.branches = nn.ModuleList(
                [EncoderBranch2d(1, channels,
                                 correct=self.feature_correction)
                 for _ in range(4)])
            if self.fusion == 'attention':
                self.fusions = nn.ModuleList(
                    [CrossSequenceAttentionFusion2d(ch) for ch in channels])
            elif self.fusion == 'attention_spatial':
                self.fusions = nn.ModuleList(
                    [CrossSequenceSpatialGateFusion2d(ch)
                     for ch in channels])
            else:  # mean 等权平均，无参数
                self.fusions = None
        self.decoder = Decoder2d(
            channels, bottleneck_ch=bottleneck_ch, num_classes=num_classes,
            multi_scale_context=self.multi_scale_context)

    def forward(self, x, return_gates=False, return_attention=False):
        """return_attention 返回 F1–F4 注意力权重 dict；
        return_gates 为旧接口别名（evaluate.py 沿用），等价。"""
        attn_weights = {}
        if self.fusion == 'none':
            inp = x[:, :1] if self.variant == 'a1' else x
            skips = self.encoder(inp)
        else:
            per_seq = [branch(x[:, i:i + 1])
                       for i, branch in enumerate(self.branches)]
            skips = []
            for scale in range(4):
                feats = [per_seq[m][scale] for m in range(4)]
                if self.fusions is not None:
                    fused, w = self.fusions[scale](feats)
                    attn_weights[f'F{scale + 1}'] = w
                else:
                    fused = torch.stack(feats, dim=0).mean(dim=0)
                skips.append(fused)
        logits = self.decoder(skips[-1], skips)
        if return_attention or return_gates:
            return logits, attn_weights
        return logits


def build_model(cfg):
    if cfg['variant'] in ('b1', 'b2', 'b3'):
        from .compare_models import build_compare_model
        return build_compare_model(cfg)
    return BraTSModel2d(
        variant=cfg['variant'],
        base_channels=cfg.get('base_channels', 32),
        bottleneck_ch=cfg.get('bottleneck_ch', 256),
        num_classes=cfg.get('num_classes', 4),
        feature_correction=cfg.get('feature_correction'),
        fusion=cfg.get('fusion'),
        multi_scale_context=cfg.get('multi_scale_context'))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
