"""1-D EfficientViM adaptation; see THIRD_PARTY_NOTICES.md."""
import torch
from torch import nn

class ConvLayer1D(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, norm=nn.BatchNorm1d,
                 act_layer=nn.ReLU, bn_weight_init=1):
        super(ConvLayer1D, self).__init__()
        self.conv = nn.Conv1d(
            in_dim,
            out_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False
        )
        self.norm = norm(num_features=out_dim) if norm else None
        self.act = act_layer() if act_layer else None

        if self.norm:
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x

class FFN(nn.Module):
    def __init__(self, in_dim, dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, dim)
        self.fc2 = nn.Linear(dim, in_dim)
        self.act = nn.GELU()

    def forward(self, x):
        # 输入 x 的形状：(B × C × N)
        x = x.transpose(1, 2)  # → (B × N × C)
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x.transpose(1, 2)

class LayerNorm1D(nn.Module):
    def __init__(self, num_channels, eps=1e-5, affine=True):
        super(LayerNorm1D, self).__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1))

    def forward(self, x):
        mean = x.mean(dim=2, keepdim=True)  # (B, C, 1)
        var = x.var(dim=2, keepdim=True, unbiased=False)
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)
        if self.affine:
            x_normalized = x_normalized * self.weight + self.bias
        return x_normalized

class HSMSSD(nn.Module):
    def __init__(self, d_model, ssd_expand=1, A_init_range=(1, 16), state_dim=16):
        super().__init__()
        self.ssd_expand = ssd_expand
        self.d_inner = int(self.ssd_expand * d_model)
        self.state_dim = state_dim

        # 修改所有卷积为1D版本
        self.BCdt_proj = ConvLayer1D(d_model, 3 * state_dim, 1, norm=None, act_layer=None)
        conv_dim = self.state_dim * 3
        self.dw = ConvLayer1D(conv_dim, conv_dim, 3, padding=1, groups=conv_dim, norm=None, act_layer=None)  # 改为1D卷积
        self.hz_proj = ConvLayer1D(d_model, 2 * self.d_inner, 1, norm=None, act_layer=None)
        self.out_proj = ConvLayer1D(self.d_inner, d_model, 1, norm=None, act_layer=None)

        # 参数初始化
        A = torch.empty(self.state_dim, dtype=torch.float32).uniform_(*A_init_range)
        self.A = nn.Parameter(A)
        self.act = nn.SiLU()
        self.D = nn.Parameter(torch.ones(1))
        self.D._no_weight_decay = True

    def forward(self, x):
        batch, _, L = x.shape

        # 移除空间reshape操作
        BCdt = self.dw(self.BCdt_proj(x))  # [B, 3*D, L]
        B, C, dt = torch.split(BCdt, [self.state_dim] * 3, dim=1)

        # 状态空间计算
        A = (dt + self.A.view(1, -1, 1)).softmax(-1)  # [B, D, L]
        AB = (A * B)  # [B, D, L]

        # 状态更新
        h = x @ AB.transpose(-2, -1)  # [B, C, D]
        h, z = torch.split(self.hz_proj(h), [self.d_inner] * 2, dim=1)
        h = self.out_proj(h * self.act(z)) + h * self.D  # [B, C, D]

        # 最终输出
        y = h @ C  # [B, C, L]
        return y, h

class EfficientViMBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=2., ssd_expand=1, state_dim=32):
        super().__init__()
        self.dim = dim
        self.mlp_ratio = mlp_ratio

        # 修改卷积层为1D版本
        self.mixer = HSMSSD(d_model=dim, ssd_expand=ssd_expand, state_dim=state_dim)

        self.norm = LayerNorm1D(dim)

        self.dwconv1 = ConvLayer1D(dim, dim, 3, padding=1, groups=dim, bn_weight_init=0)  # 1D卷积
        self.dwconv2 = ConvLayer1D(dim, dim, 3, padding=1, groups=dim, bn_weight_init=0)  # 1D卷积

        self.ffn = FFN(in_dim=dim, dim=int(dim * mlp_ratio))

        # 调整alpha参数维度
        self.alpha = nn.Parameter(0.5 * torch.ones(4, dim), requires_grad=True)

    def forward(self, x):
        # 输入维度转换 [B, N, C] -> [B, C, N]

        # 调整alpha维度
        alpha = torch.sigmoid(self.alpha).view(4, -1, 1)  # [4, C, 1]

        # 残差连接计算
        x = (1 - alpha[0]) * x + alpha[0] * self.dwconv1(x)
        x_prev = x
        x, h = self.mixer(self.norm(x))  # 直接处理通道维度
        x = (1 - alpha[1]) * x_prev + alpha[1] * x
        x = (1 - alpha[2]) * x + alpha[2] * self.dwconv2(x)
        x = (1 - alpha[3]) * x + alpha[3] * self.ffn(x)

        # 输出维度转换 [B, C, N] -> [B, N, C]
        return x

class EfficientViMBlock_no_res(nn.Module):
    def __init__(self, dim, mlp_ratio=2., ssd_expand=1, state_dim=32):
        super().__init__()
        self.dim = dim
        self.mlp_ratio = mlp_ratio

        # 修改卷积层为1D版本
        self.mixer = HSMSSD(d_model=dim, ssd_expand=ssd_expand, state_dim=state_dim)

        self.norm = LayerNorm1D(dim)

        self.dwconv1 = ConvLayer1D(dim, dim, 3, padding=1, groups=dim, bn_weight_init=0)  # 1D卷积
        self.dwconv2 = ConvLayer1D(dim, dim, 3, padding=1, groups=dim, bn_weight_init=0)  # 1D卷积

        self.ffn = FFN(in_dim=dim, dim=int(dim * mlp_ratio))

        # 调整alpha参数维度
        self.alpha = nn.Parameter(0.5 * torch.ones(4, dim), requires_grad=True)

    def forward(self, x):
        # 普通残差连接结构
        x = x + self.dwconv1(x)
        # x = self.dwconv1(x)

        x_res = x
        x, _ = self.mixer(self.norm(x))
        x = x_res + x
        # x = x_res

        x = x + self.dwconv2(x)
        x = x + self.ffn(x)
        # x = self.dwconv2(x)
        # x = self.ffn(x)

        return x
