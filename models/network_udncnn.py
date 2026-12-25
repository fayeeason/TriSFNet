import torch
import torch.nn as nn
import torch.nn.init as init

class DnCNN(nn.Module):

    def __init__(self, depth=15, n_channels=64, image_channels=1,
                 use_bnorm=True, kernel_size=3):
        super(DnCNN, self).__init__()
        kernel_size = 3
        padding = 1
        layers = []

        layers.append(nn.Conv2d(in_channels=image_channels,
                                out_channels=n_channels,
                                kernel_size=kernel_size,
                                padding=padding,
                                bias=True))
        layers.append(nn.ReLU(inplace=True))

        for _ in range(depth - 2):
            layers.append(nn.Conv2d(in_channels=n_channels,
                                    out_channels=n_channels,
                                    kernel_size=kernel_size,
                                    padding=padding,
                                    bias=False))

            layers.append(nn.BatchNorm2d(n_channels, eps=0.0001, momentum=0.95))
            layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Conv2d(in_channels=n_channels,
                                out_channels=image_channels,
                                kernel_size=kernel_size,
                                padding=padding,
                                bias=False))
        self.dncnn = nn.Sequential(*layers)
        self._initialize_weights()

    def forward(self, x):
        y = x
        out = self.dncnn(x)
        return y - out

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):

                init.orthogonal_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):

                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()

        self.enc1 = self._ds_conv_block(in_channels, 64)
        self.enc2 = self._ds_conv_block(64, 128)
        self.enc3 = self._ds_conv_block(128, 256)
        self.enc4 = self._ds_conv_block(256, 512)
        self.pool = nn.MaxPool2d(2)

        self.up3 = self._upsample_block(512, 256)
        self.dec3 = self._conv_block(512, 256)

        self.up2 = self._upsample_block(256, 128)
        self.dec2 = self._conv_block(256, 128)

        self.up1 = self._upsample_block(128, 64)
        self.dec1 = self._conv_block(128, 64)

        self.final = nn.Sequential(
            nn.Conv2d(64, out_channels, 1),
            nn.ReLU(inplace=True))

    def _ds_conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch),
            nn.Conv2d(in_ch, out_ch, 1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def _upsample_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(e4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))

        return self.final(d1) + x

class SerialFusionNet(nn.Module):
    def __init__(self):
        super(SerialFusionNet, self).__init__()

        self.dncnn = DnCNN()

        self.unet = UNet()

        self.fusion = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 3, padding=1)
        )

    def forward(self, x):

        dncnn_out = self.dncnn(x)

        unet_out = self.unet(dncnn_out)

        fused = self.fusion(unet_out)

        return fused

class AblationNet(nn.Module):
    def __init__(self, use_dncnn=True, use_unet=True, use_fusion=True):
        super(AblationNet, self).__init__()

        self.use_dncnn = use_dncnn
        self.use_unet = use_unet
        self.use_fusion = use_fusion

        if self.use_dncnn:
            self.dncnn = DnCNN()

        if self.use_unet:
            self.unet = UNet()

        if self.use_fusion:
            self.fusion = nn.Sequential(
                nn.Conv2d(1, 64, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 1, 3, padding=1)
            )

    def forward(self, x):
        out = x

        if self.use_dncnn:
            out = self.dncnn(out)

        if self.use_unet:
            out = self.unet(out)

        if self.use_fusion:
            out = self.fusion(out)

        return out

class BaselineDnCNN(nn.Module):
    def __init__(self, depth=17, n_channels=64, image_channels=1, use_bnorm=True, kernel_size=3):
        super(BaselineDnCNN, self).__init__()
        kernel_size = 3
        padding = 1
        layers = []

        layers.append(nn.Conv2d(in_channels=image_channels, out_channels=n_channels, kernel_size=kernel_size, padding=padding, bias=True))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(depth-2):
            layers.append(nn.Conv2d(in_channels=n_channels, out_channels=n_channels, kernel_size=kernel_size, padding=padding, bias=False))
            layers.append(nn.BatchNorm2d(n_channels, eps=0.0001, momentum = 0.95))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(in_channels=n_channels, out_channels=image_channels, kernel_size=kernel_size, padding=padding, bias=False))
        self.dncnn = nn.Sequential(*layers)
        self._initialize_weights()

    def forward(self, x):
        y = x
        out = self.dncnn(x)
        return y-out

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.orthogonal_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
