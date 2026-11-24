import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Group A: AttentionResNetUNet ---
class SelfAttentionBlock(nn.Module):
    """
    U-Netのボトルネック特徴に対するSelf-Attention機構（Group A）。
    時間方向の特徴間にAttentionを適用する。補完に利用する情報の寄与は別途検証が必要。
    """
    def __init__(self, in_channels):
        super().__init__()
        self.query = nn.Conv1d(in_channels, in_channels // 8, kernel_size=1)
        self.key   = nn.Conv1d(in_channels, in_channels // 8, kernel_size=1)
        self.value = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch, C, width = x.size()
        proj_query = self.query(x).view(batch, -1, width).permute(0, 2, 1)
        proj_key   = self.key(x).view(batch, -1, width)
        energy     = torch.bmm(proj_query, proj_key)
        attention  = F.softmax(energy, dim=-1)
        proj_value = self.value(x).view(batch, -1, width)
        out        = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out        = out.view(batch, C, width)
        return self.gamma * out + x

class ResidualBlock(nn.Module):
    """
    1次元畳み込み層を用いた標準的な残差ブロック（Residual Block）。
    """
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)

class AttentionResNetUNet(nn.Module):
    """
    Self-Attentionを備えた1次元U-Net。内部で12chの残差を推定し、入力波形に加えて出力する。
    """
    def __init__(self):
        super().__init__()
        self.enc1_in = nn.Sequential(nn.Conv1d(24, 128, 31, 2, 15), nn.BatchNorm1d(128), nn.ReLU())
        self.enc1_res = nn.Sequential(ResidualBlock(128), ResidualBlock(128))
        self.enc2_in = nn.Sequential(nn.Conv1d(128, 256, 3, 2, 1), nn.BatchNorm1d(256), nn.ReLU())
        self.enc2_res = nn.Sequential(ResidualBlock(256), ResidualBlock(256))
        self.enc3_in = nn.Sequential(nn.Conv1d(256, 512, 3, 2, 1), nn.BatchNorm1d(512), nn.ReLU())
        self.enc3_res = nn.Sequential(ResidualBlock(512), ResidualBlock(512), ResidualBlock(512))
        self.enc4_in = nn.Sequential(nn.Conv1d(512, 1024, 3, 2, 1), nn.BatchNorm1d(1024), nn.ReLU())
        self.enc4_res = nn.Sequential(ResidualBlock(1024), ResidualBlock(1024), ResidualBlock(1024))
        self.attention = SelfAttentionBlock(1024)
        self.dec4_in = nn.Sequential(nn.Conv1d(1024 + 512, 512, 3, 1, 1), nn.BatchNorm1d(512), nn.ReLU())
        self.dec4_res = ResidualBlock(512)
        self.dec3_in = nn.Sequential(nn.Conv1d(512 + 256, 256, 3, 1, 1), nn.BatchNorm1d(256), nn.ReLU())
        self.dec3_res = ResidualBlock(256)
        self.dec2_in = nn.Sequential(nn.Conv1d(256 + 128, 128, 3, 1, 1), nn.BatchNorm1d(128), nn.ReLU())
        self.dec2_res = ResidualBlock(128)
        self.dec1_in = nn.Sequential(nn.Conv1d(128, 64, 3, 1, 1), nn.BatchNorm1d(64), nn.ReLU())
        self.dec1_res = ResidualBlock(64)
        self.final = nn.Conv1d(64, 12, 1)
    def forward(self, x):
        e1 = self.enc1_res(self.enc1_in(x))
        e2 = self.enc2_res(self.enc2_in(e1))
        e3 = self.enc3_res(self.enc3_in(e2))
        e4 = self.enc4_res(self.enc4_in(e3))
        e4 = self.attention(e4)
        d4 = torch.cat([F.interpolate(e4, size=e3.shape[2], mode='linear', align_corners=False), e3], dim=1)
        d4 = self.dec4_res(self.dec4_in(d4))
        d3 = torch.cat([F.interpolate(d4, size=e2.shape[2], mode='linear', align_corners=False), e2], dim=1)
        d3 = self.dec3_res(self.dec3_in(d3))
        d2 = torch.cat([F.interpolate(d3, size=e1.shape[2], mode='linear', align_corners=False), e1], dim=1)
        d2 = self.dec2_res(self.dec2_in(d2))
        d1 = F.interpolate(d2, size=x.shape[2], mode='linear', align_corners=False)
        out = self.final(self.dec1_res(self.dec1_in(d1)))
        return x[:, :12, :] + out

# --- Group B: BasicUNet ---
class BasicUNet(nn.Module):
    """
    Self-Attention機構と深い残差ブロックを持つGroup Aに対し、標準的な畳み込みブロックと大域的な残差結合（Global Residual）のみで構成されるシンプルな1次元U-Netモデル（Group B）。
    24ch入力から残差を推定し、入力波形に加えて12chを出力する。後段で元波形とブレンドする。
    """
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv1d(24, 128, 7, 2, 3), nn.BatchNorm1d(128), nn.ReLU()) 
        self.enc2 = nn.Sequential(nn.Conv1d(128, 256, 3, 2, 1), nn.BatchNorm1d(256), nn.ReLU()) 
        self.enc3 = nn.Sequential(nn.Conv1d(256, 512, 3, 2, 1), nn.BatchNorm1d(512), nn.ReLU()) 
        self.enc4 = nn.Sequential(nn.Conv1d(512, 1024, 3, 2, 1), nn.BatchNorm1d(1024), nn.ReLU())
        self.dec4 = nn.Sequential(nn.Conv1d(1024 + 512, 512, 3, 1, 1), nn.BatchNorm1d(512), nn.ReLU()) 
        self.dec3 = nn.Sequential(nn.Conv1d(512 + 256, 256, 3, 1, 1), nn.BatchNorm1d(256), nn.ReLU()) 
        self.dec2 = nn.Sequential(nn.Conv1d(256 + 128, 128, 3, 1, 1), nn.BatchNorm1d(128), nn.ReLU())
        self.dec1 = nn.Sequential(nn.Conv1d(128, 64, 3, 1, 1), nn.BatchNorm1d(64), nn.ReLU())
        self.final = nn.Conv1d(64, 12, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d4 = torch.cat([F.interpolate(e4, size=e3.shape[2], mode='linear', align_corners=False), e3], dim=1)
        d4 = self.dec4(d4)
        d3 = torch.cat([F.interpolate(d4, size=e2.shape[2], mode='linear', align_corners=False), e2], dim=1)
        d3 = self.dec3(d3)
        d2 = torch.cat([F.interpolate(d3, size=e1.shape[2], mode='linear', align_corners=False), e1], dim=1)
        d2 = self.dec2(d2)
        d1 = F.interpolate(d2, size=x.shape[2], mode='linear', align_corners=False)
        d1 = self.dec1(d1)
        out = self.final(d1)
        input_signal = x[:, :12, :] 
        return input_signal + out