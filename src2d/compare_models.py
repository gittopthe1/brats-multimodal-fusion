"""外部对比模型 B1–B3（四序列拼接输入，同一划分/预处理/损失/训练配置）。

按指导教师意见（2026-12-24）补充：光与自有拼接基线 A2 对比说服力
不足，需与经典分割网络同表对比。三者均为 2D、输入 [B,4,H,W]
（flair/t1/t1ce/t2 拼接）、输出 [B,4,H,W] logits，通道宽度与主模型
一致（32/64/128/256）以保证对比公平；forward 接口与 BraTSModel2d
一致（return_attention 返回空 dict），训练/评估管线无需改动。

B1 Attention U-Net（Oktay et al., 2018）：U-Net 跳跃连接处加注意力门，
   以解码器深层特征为门控信号抑制浅层无关响应。
B2 UNet++（Zhou et al., 2018）：嵌套密集跳跃连接，X[i][j] 节点融合
   同层全部前序节点与下层上采样特征，缩小编解码语义差距。
B3 DeepLabv3+（Chen et al., 2018）：编码器输出步长 8，ASPP 空洞
   金字塔（dilation 1/6/12/18 + 图像级池化）聚合上下文，解码器
   融合低层特征恢复边界。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import ConvBlock2d


class _CompareBase(nn.Module):
    variant = ''

    def forward(self, x, return_gates=False, return_attention=False):
        logits = self._forward(x)
        if return_attention or return_gates:
            return logits, {}
        return logits

    def _forward(self, x):  # pragma: no cover - 子类实现
        raise NotImplementedError


def _channels(base_channels):
    return [base_channels * (2 ** i) for i in range(4)]  # 32/64/128/256


class AttentionGate2d(nn.Module):
    """Attention U-Net 注意力门：g 为门控（深层），x 为跳跃特征。"""

    def __init__(self, skip_ch, gate_ch, inter_ch):
        super().__init__()
        self.w_skip = nn.Sequential(
            nn.Conv2d(skip_ch, inter_ch, 1, bias=False),
            nn.InstanceNorm2d(inter_ch, affine=True))
        self.w_gate = nn.Sequential(
            nn.Conv2d(gate_ch, inter_ch, 1, bias=False),
            nn.InstanceNorm2d(inter_ch, affine=True))
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, 1, bias=False),
            nn.InstanceNorm2d(1, affine=True),
            nn.Sigmoid())

    def forward(self, skip, gate):
        if gate.shape[2:] != skip.shape[2:]:
            gate = F.interpolate(gate, size=skip.shape[2:],
                                 mode='bilinear', align_corners=False)
        alpha = self.psi(F.leaky_relu(
            self.w_skip(skip) + self.w_gate(gate), 0.01, inplace=True))
        return skip * alpha


class AttentionUNet2d(_CompareBase):
    variant = 'b1'

    def __init__(self, base_channels=32, bottleneck_ch=256, num_classes=4):
        super().__init__()
        ch = _channels(base_channels)
        self.channels = ch
        self.enc = nn.ModuleList()
        self.downs = nn.ModuleList()
        prev = 4
        for i, c in enumerate(ch):
            self.enc.append(ConvBlock2d(prev, c))
            if i < len(ch) - 1:
                self.downs.append(nn.Conv2d(c, c, 2, stride=2))
            prev = c
        self.down_bottleneck = nn.Conv2d(ch[-1], bottleneck_ch, 2, stride=2)
        self.bottleneck = ConvBlock2d(bottleneck_ch, bottleneck_ch)
        self.ups = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.dec = nn.ModuleList()
        prev = bottleneck_ch
        for c in reversed(ch):
            self.ups.append(nn.ConvTranspose2d(prev, c, 2, stride=2))
            self.gates.append(AttentionGate2d(c, c, max(c // 2, 8)))
            self.dec.append(ConvBlock2d(c * 2, c))
            prev = c
        self.head = nn.Conv2d(ch[0], num_classes, 1)

    def _forward(self, x):
        skips = []
        for i, block in enumerate(self.enc):
            x = block(x)
            skips.append(x)
            if i < len(self.enc) - 1:
                x = self.downs[i](x)
        x = self.bottleneck(self.down_bottleneck(x))
        for i, (up, gate, block) in enumerate(
                zip(self.ups, self.gates, self.dec)):
            skip = skips[len(skips) - 1 - i]
            x = up(x)
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear',
                                  align_corners=False)
            x = block(torch.cat([x, gate(skip, x)], dim=1))
        return self.head(x)


class UNetPlusPlus2d(_CompareBase):
    """UNet++ 深度 4（X00–X40），节点通道 32/64/128/256/256。

    X[i][0] 为编码节点；X[i][j>0] 融合 X[i][0..j-1] 与上采样
    X[i+1][j-1]。输出取 X[0][4]（全深度监督的最终节点，不做深监督
    平均，与其他模型单输出口径一致）。
    """

    variant = 'b2'

    def __init__(self, base_channels=32, bottleneck_ch=256, num_classes=4):
        super().__init__()
        ch = _channels(base_channels) + [bottleneck_ch]
        self.channels = ch
        self.depth = len(ch)
        self.nodes = nn.ModuleDict()
        self.ups = nn.ModuleDict()
        self.downs = nn.ModuleList(
            [nn.Conv2d(ch[i], ch[i], 2, stride=2)
             for i in range(self.depth - 1)])
        for i in range(self.depth):
            for j in range(self.depth - i):
                if j == 0:
                    in_ch = 4 if i == 0 else ch[i - 1]
                else:
                    in_ch = ch[i] * j + ch[i + 1]
                    self.ups[f'{i}_{j}'] = nn.ConvTranspose2d(
                        ch[i + 1], ch[i + 1], 2, stride=2)
                self.nodes[f'{i}_{j}'] = ConvBlock2d(in_ch, ch[i])
        self.head = nn.Conv2d(ch[0], num_classes, 1)

    def _forward(self, x):
        feats = {}
        # 按 j（嵌套层级）外层遍历：X[i][j] 依赖 X[i][<j] 与 X[i+1][j-1]
        for j in range(self.depth):
            for i in range(self.depth - j):
                if j == 0:
                    inp = x if i == 0 else self.downs[i - 1](feats[(i - 1, 0)])
                    feats[(i, j)] = self.nodes[f'{i}_{j}'](inp)
                else:
                    up = self.ups[f'{i}_{j}'](feats[(i + 1, j - 1)])
                    target = feats[(i, 0)].shape[2:]
                    if up.shape[2:] != target:
                        up = F.interpolate(up, size=target, mode='bilinear',
                                           align_corners=False)
                    inp = torch.cat(
                        [feats[(i, k)] for k in range(j)] + [up], dim=1)
                    feats[(i, j)] = self.nodes[f'{i}_{j}'](inp)
        return self.head(feats[(0, self.depth - 1)])


class _ASPPBranch(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, dilation):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel,
                      padding=dilation * (kernel // 2), dilation=dilation,
                      bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True))

    def forward(self, x):
        return self.block(x)


class DeepLabV3Plus2d(_CompareBase):
    """DeepLabv3+：输出步长 8，ASPP dilation 1/6/12/18 + 图像级池化。

    编码：32@H -> 64@H/2 -> 128@H/4 -> 256@H/8（步长卷积下采样，
    与主模型同为 3 次下采样）；ASPP 分支通道 128，拼接 640 后 1x1
    投影 256；解码上采样至 H/2 与低层 64 通道特征（1x1 降至 48）
    拼接细化，再上采样回 H 出头。
    """

    variant = 'b3'

    def __init__(self, base_channels=32, bottleneck_ch=256, num_classes=4):
        super().__init__()
        ch = _channels(base_channels)
        self.channels = ch
        self.stem = ConvBlock2d(4, ch[0])
        self.enc2 = ConvBlock2d(ch[0], ch[1])
        self.enc3 = ConvBlock2d(ch[1], ch[2])
        self.enc4 = ConvBlock2d(ch[2], ch[3])
        self.downs = nn.ModuleList(
            [nn.Conv2d(ch[i], ch[i], 2, stride=2) for i in range(3)])
        branch_ch = 128
        self.aspp = nn.ModuleList(
            [_ASPPBranch(ch[3], branch_ch, 1, 1)]
            + [_ASPPBranch(ch[3], branch_ch, 3, d) for d in (6, 12, 18)])
        # 图像级池化后为 1x1，InstanceNorm 无空间方差可用，只做 conv+激活
        self.aspp_pool = nn.Sequential(
            nn.Conv2d(ch[3], branch_ch, 1, bias=False),
            nn.LeakyReLU(0.01, inplace=True))
        self.aspp_fuse = nn.Sequential(
            nn.Conv2d(branch_ch * 5, bottleneck_ch, 1, bias=False),
            nn.InstanceNorm2d(bottleneck_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True))
        self.low_proj = nn.Sequential(
            nn.Conv2d(ch[1], 48, 1, bias=False),
            nn.InstanceNorm2d(48, affine=True),
            nn.LeakyReLU(0.01, inplace=True))
        self.decoder = ConvBlock2d(bottleneck_ch + 48, ch[2])
        self.refine = ConvBlock2d(ch[2], ch[0])
        self.head = nn.Conv2d(ch[0], num_classes, 1)

    def _forward(self, x):
        size = x.shape[2:]
        x = self.stem(x)
        low = self.enc2(self.downs[0](x))            # 64 @ H/2
        x = self.enc3(self.downs[1](low))            # 128 @ H/4
        x = self.enc4(self.downs[2](x))              # 256 @ H/8
        pooled = F.adaptive_avg_pool2d(x, 1)
        pooled = F.interpolate(self.aspp_pool(pooled), size=x.shape[2:],
                               mode='bilinear', align_corners=False)
        x = self.aspp_fuse(torch.cat(
            [b(x) for b in self.aspp] + [pooled], dim=1))
        x = F.interpolate(x, size=low.shape[2:], mode='bilinear',
                          align_corners=False)
        x = self.decoder(torch.cat([x, self.low_proj(low)], dim=1))
        x = F.interpolate(x, size=size, mode='bilinear',
                          align_corners=False)
        return self.head(self.refine(x))


COMPARE_MODELS = {
    'b1': AttentionUNet2d,
    'b2': UNetPlusPlus2d,
    'b3': DeepLabV3Plus2d,
}


def build_compare_model(cfg):
    variant = cfg['variant']
    assert variant in COMPARE_MODELS, variant
    return COMPARE_MODELS[variant](
        base_channels=cfg.get('base_channels', 32),
        bottleneck_ch=cfg.get('bottleneck_ch', 256),
        num_classes=cfg.get('num_classes', 4))
