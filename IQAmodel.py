import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward


class TransmissionEstimator(nn.Module):

    def __init__(self, in_channels=3, mid_channels=16):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Conv2d(mid_channels, 1, kernel_size=3, padding=1)

    def forward(self, x):
        # x: (B,3,H,W)
        x = self.conv1(x)
        x = self.conv2(x)
        t = torch.sigmoid(self.conv3(x))  # (B,1,H,W)
        return t


class SpatialEncoder(nn.Module):


    def __init__(self, in_channels=64, base_channels=64):
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4

        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )

        self.down1 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(c2, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
        )

        self.down2 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(c3, c3, kernel_size=3, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
        )

        self.fuse2 = nn.Conv2d(c2, base_channels, kernel_size=1)
        self.fuse3 = nn.Conv2d(c3, base_channels, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape

        f1 = self.block1(x)
        f2 = self.down1(f1)
        f2 = self.block2(f2)
        f3 = self.down2(f2)
        f3 = self.block3(f3)

        f2_up = F.interpolate(f2, size=(H, W), mode="bilinear", align_corners=False)
        f2_up = self.fuse2(f2_up)

        f3_up = F.interpolate(f3, size=(H, W), mode="bilinear", align_corners=False)
        f3_up = self.fuse3(f3_up)

        fused = f1 + f2_up + f3_up
        return fused


class WaveletBranch(nn.Module):

    def __init__(self, in_channels=64, wave="haar", levels=2, out_channels=64):
        super().__init__()
        self.dwt = DWTForward(J=levels, wave=wave, mode="symmetric")
        self.levels = levels
        self.low_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.high_convs = nn.ModuleList()
        for _ in range(levels):
            self.high_convs.append(
                nn.Conv2d(in_channels * 3, out_channels, kernel_size=1)
            )

    def forward(self, x):
        B, C, H, W = x.shape
        Yl, Yh = self.dwt(x)

        low = self.low_conv(Yl)  # (B,out,H/2^J,W/2^J)

        feats = []
        
        for level, h in enumerate(Yh):
            B2, C2, D, hH, hW = h.shape
            assert C2 == C
            h_reshaped = h.view(B2, C2 * D, hH, hW)
            hc = self.high_convs[level](h_reshaped)
            feats.append(hc)

        feats.append(low)

        up_feats = []
        for f in feats:
            up = F.interpolate(f, size=(H, W), mode="bilinear", align_corners=False)
            up_feats.append(up)

        wave_feat = torch.stack(up_feats, dim=0).mean(dim=0)  # (B,out,H,W)
        return wave_feat


class SpatialWaveletInteraction(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.conv_reduce = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.conv_att = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, Fs, Fw):

        z = torch.cat([Fs, Fw], dim=1)
        z = self.conv_reduce(z)
        att = torch.sigmoid(self.conv_att(z))

        fused = att * Fs + (1.0 - att) * Fw
        return fused


class PhysicsGuidedWaveletIQA(nn.Module):

    def __init__(self,
                 img_channels=3,
                 stem_channels=64,
                 wave_levels=2,
                 wave_type="haar",
                 mlp_hidden=128):
        super().__init__()

        self.bg_fc = nn.Sequential(
            nn.Linear(img_channels, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, img_channels)
        )

        self.bg_conv = nn.Conv2d(img_channels, img_channels, kernel_size=1)

        self.t_estimator = TransmissionEstimator(in_channels=img_channels)

        self.stem = nn.Sequential(
            nn.Conv2d(img_channels, stem_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(inplace=True),
        )

        self.spatial_encoder = SpatialEncoder(in_channels=stem_channels,
                                              base_channels=stem_channels)
        self.wavelet_branch = WaveletBranch(in_channels=stem_channels,
                                            wave=wave_type,
                                            levels=wave_levels,
                                            out_channels=stem_channels)

        self.interaction = SpatialWaveletInteraction(channels=stem_channels)

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.mlp = nn.Sequential(
            nn.Linear(stem_channels + 4, mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_hidden, 1)
        )

    def forward(self, x):

        B, C, H, W = x.shape

        bg_mean = x.mean(dim=(2, 3))
        bg_embed = self.bg_fc(bg_mean)
        bg_vec = bg_mean + bg_embed

        bg_map = bg_vec.view(B, C, 1, 1).expand(-1, -1, H, W)
        bg_map = self.bg_conv(bg_map)

        t_map = self.t_estimator(x)
        t_clamped = t_map.clamp(min=1e-3, max=1.0)

        J_hat = (x - bg_map * (1.0 - t_clamped)) / t_clamped

        feat0 = self.stem(J_hat)

        Fs = self.spatial_encoder(feat0)
        Fw = self.wavelet_branch(feat0)

        F_fused = self.interaction(Fs, Fw)

        g = self.global_pool(F_fused).view(B, -1)
        t_global = t_map.mean(dim=(2, 3))

        feat_final = torch.cat([g, bg_vec, t_global], dim=1)

        score = self.mlp(feat_final)
        return score



if __name__ == "__main__":
    torch.cuda.set_device(0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    B, C, H, W = 8, 3, 480, 640
    x = torch.randn(B, C, H, W).to(device)

    model = PhysicsGuidedWaveletIQA(img_channels=3,
                                    stem_channels=64,
                                    wave_levels=2,
                                    wave_type="haar",
                                    mlp_hidden=128).to(device)
    with torch.no_grad():
        y = model(x)
    print("Input shape :", x.shape)
    print("Output shape:", y.shape)
