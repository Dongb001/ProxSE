import torch
import torch.nn as nn
import torch.nn.functional as F

class LightTFGate(nn.Module):
    """
    Time-first lightweight TF-wise gate.
    Input: x (B, F, T, C_in)
    Outputs:
      - G_res: (B, F, T, 1)  # residual scaling factor ready for X * G_res
      - logits: (B, F, T)    # pre-activation logits (useful for auxiliary loss / monitoring)
    Design:
      - depthwise temporal convs (per-frequency 1D conv via Conv2d with kernel=(1,k), groups=C_in)
      - pointwise conv to mix freq channels
      - small conv + out_conv to produce logits
    """
    def __init__(self, C_in, C_mid=32, alpha=0.2, dilations=(1, 2, 4), base_k=3):
        super().__init__()
        self.alpha = float(alpha)
        self.C_in = C_in
        self.C_mid = C_mid

        # depthwise temporal convs (multi-scale via dilations)
        self.dw_convs = nn.ModuleList()
        for d in dilations:
            k = base_k
            # padding along time dimension to keep T (padding for (1,k) kernel with dilation d)
            pad_t = (k // 2) * d
            conv = nn.Conv2d(
                in_channels=C_in,
                out_channels=C_in,
                kernel_size=(1, k),
                padding=(0, pad_t),
                dilation=(1, d),
                groups=C_in,
                bias=False
            )
            self.dw_convs.append(conv)

        # pointwise to mix frequency/channel information
        self.pw = nn.Conv2d(C_in, C_mid, kernel_size=1, bias=True)
        # small conv to increase representation capacity
        self.conv2 = nn.Conv2d(C_mid, C_mid, kernel_size=3, padding=1, bias=True)
        # normalization and activation
        self.gn = nn.GroupNorm(num_groups=max(1, C_mid // 8), num_channels=C_mid)
        # final projection to single-channel logits (TF map)
        self.out_conv = nn.Conv2d(C_mid, 1, kernel_size=1, bias=True)
        # ensure logits bias starts at 0 -> gate ~ 0 -> G_res ~ 1 initially
        nn.init.constant_(self.out_conv.bias, 0.0)

        # weight init
        for m in self.dw_convs:
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.pw.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.out_conv.weight, nonlinearity='linear')

    def forward(self, x):
        """
        x: (B, F, T, C_in)
        returns:
          G_res: (B, F, T, 1)
          logits: (B, F, T)
        """
        B, Fr, T, C = x.shape
        assert C == self.C_in, f"Expected C_in={self.C_in}, got {C}"

        # permute to (B, C_in, F, T) for Conv2d
        x_in = x.permute(0, 3, 1, 2).contiguous()  # (B, C_in, F, T)

        # multi-scale depthwise temporal convs (sum)
        out_sum = None
        for conv in self.dw_convs:
            out = conv(x_in)  # (B, C_in, F, T)
            out_sum = out if out_sum is None else (out_sum + out)
        x = out_sum  # (B, C_in, F, T)

        # pointwise cross-frequency mixing
        x = self.pw(x)   # (B, C_mid, F, T)
        x = self.gn(x)
        x = F.relu(x)
        x = self.conv2(x)  # (B, C_mid, F, T)
        x = F.relu(x)

        # logits -> (B, 1, F, T) -> squeeze -> (B, F, T)
        logits = self.out_conv(x).squeeze(1)

        # gate residual factor in (-alpha, +alpha) then shifted to [1-alpha, 1+alpha]
        G = self.alpha * torch.tanh(logits)   # (B, F, T)

        G_res = G.unsqueeze(-1)            # (B, F, T, 1)

        return G_res, logits
