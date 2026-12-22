"""四分支 3D U-Net + 多尺度跨模态门控融合（A1–A5 五种设置共用一套装配代码）。

A1 单模态(仅FLAIR) / A2 四模态直接拼接(基线) / A3 单尺度门控(仅F4)
A4 多尺度门控协同融合(完整模型) / A5 多尺度等权平均(去门控)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class EncoderBranch(nn.Module):
    """单条编码分支：4 个阶段，阶段间步长2卷积下采样。返回各阶段特征列表。"""

    def __init__(self, in_ch, channels):
        super().__init__()
        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        prev = in_ch
        for i, ch in enumerate(channels):
            self.stages.append(ConvBlock(prev, ch))
            if i < len(channels) - 1:
                self.downs.append(nn.Conv3d(ch, ch, 2, stride=2))
            prev = ch

    def forward(self, x):
        feats = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            feats.append(x)
            if i < len(self.stages) - 1:
                x = self.downs[i](x)
        return feats


class GatedFusion(nn.Module):
    """通道级跨模态门控融合：GAP -> MLP -> 模态维 Softmax -> 加权和。

    输入: list of [B, C, D, H, W]（M 个模态同尺度特征）
    输出: 融合特征 [B, C, D, H, W], 门控权重 [B, M, C]
    """

    def __init__(self, channels, num_modalities=4, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(channels * num_modalities, hidden),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(hidden, channels * num_modalities),
        )
        self.num_modalities = num_modalities
        self.channels = channels

    def forward(self, feats):
        pooled = torch.cat([f.mean(dim=(2, 3, 4)) for f in feats], dim=1)  # [B, M*C]
        logits = self.mlp(pooled).view(-1, self.num_modalities, self.channels)
        weights = F.softmax(logits, dim=1)  # 模态维归一化
        stacked = torch.stack(feats, dim=1)  # [B, M, C, D, H, W]
        fused = (stacked * weights[:, :, :, None, None, None]).sum(dim=1)
        return fused, weights


class Decoder(nn.Module):
    """瓶颈层在 F4 之下再下采样一级（128³ 输入时为 8³、256 通道），
    随后逐级上采样并与 F4→F1 跳跃连接拼接。"""

    def __init__(self, channels, bottleneck_ch, num_classes=4):
        super().__init__()
        self.down = nn.Conv3d(channels[-1], bottleneck_ch, 2, stride=2)
        self.bottleneck = ConvBlock(bottleneck_ch, bottleneck_ch)
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()
        prev = bottleneck_ch
        for ch in reversed(channels):
            self.ups.append(nn.ConvTranspose3d(prev, ch, 2, stride=2))
            self.blocks.append(ConvBlock(ch * 2, ch))
            prev = ch
        self.head = nn.Conv3d(channels[0], num_classes, 1)

    def forward(self, bottleneck_in, skips):
        """skips: [F1, F2, F3, F4] 由浅到深；bottleneck_in 为 F4 融合特征。"""
        x = self.bottleneck(self.down(bottleneck_in))
        for i, (up, block) in enumerate(zip(self.ups, self.blocks)):
            skip = skips[len(skips) - 1 - i]
            x = up(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        return self.head(x)


class BraTSModel(nn.Module):
    """variant: a1/a2/a3/a4/a5。输入 [B, 4, D, H, W]（a1 只取第0通道 FLAIR）。"""

    def __init__(self, variant='a4', base_channels=16, num_classes=4):
        super().__init__()
        assert variant in ('a1', 'a2', 'a3', 'a4', 'a5'), variant
        self.variant = variant
        channels = [base_channels * (2 ** i) for i in range(4)]  # 16/32/64/128
        self.channels = channels
        if variant in ('a1', 'a2'):
            in_ch = 1 if variant == 'a1' else 4
            self.encoder = EncoderBranch(in_ch, channels)
            self.branches = None
            self.fusions = None
        else:
            self.encoder = None
            self.branches = nn.ModuleList([EncoderBranch(1, channels) for _ in range(4)])
            if variant == 'a5':
                self.fusions = None  # 等权平均，无参数
            elif variant == 'a3':
                self.fusions = nn.ModuleList([None, None, None, GatedFusion(channels[3])])
            else:  # a4
                self.fusions = nn.ModuleList([GatedFusion(ch) for ch in channels])
        self.decoder = Decoder(channels, bottleneck_ch=channels[-1] * 2, num_classes=num_classes)

    def forward(self, x, return_gates=False):
        gates = {}
        if self.variant in ('a1', 'a2'):
            inp = x[:, :1] if self.variant == 'a1' else x
            skips = self.encoder(inp)
        else:
            per_modality = [branch(x[:, i:i + 1]) for i, branch in enumerate(self.branches)]
            skips = []
            for scale in range(4):
                feats = [per_modality[m][scale] for m in range(4)]
                fusion = self.fusions[scale] if self.fusions is not None else None
                if fusion is not None:
                    fused, w = fusion(feats)
                    gates[f'F{scale + 1}'] = w
                else:
                    fused = torch.stack(feats, dim=0).mean(dim=0)
                skips.append(fused)
        logits = self.decoder(skips[-1], skips)
        if return_gates:
            return logits, gates
        return logits


def build_model(cfg):
    return BraTSModel(variant=cfg['variant'],
                      base_channels=cfg.get('base_channels', 16),
                      num_classes=cfg.get('num_classes', 4))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
