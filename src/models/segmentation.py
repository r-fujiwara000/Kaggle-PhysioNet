# Based on "PhysioNet - ECG - streamlined inference" by tonylica (Apache License 2.0); modified.
import os
import sys

import torch.nn as nn
import timm

# Stage0〜2 のコード（hengck23 氏の公開物）は同梱していない。libs/ に別途配置する。
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "libs"))

try:
    from stage2_model import MyCoordUnetDecoder, encode_with_resnet
except ImportError as e:
    _STAGE2_IMPORT_ERROR = str(e)
    MyCoordUnetDecoder = None
    encode_with_resnet = None

class Net3(nn.Module):
    """
    ResNet34とU-Netを組み合わせたStage 2用の画像セグメンテーションモデル。
4行分の波形ヒートマップのlogitsを出力する。電圧と信頼度への変換はpipeline側で行う。
    """
    def __init__(self, pretrained=True):
        super().__init__()
        if MyCoordUnetDecoder is None or encode_with_resnet is None:
            raise ImportError(
                f"Failed to import stage2_model: {_STAGE2_IMPORT_ERROR}\n"
                f"Make sure stage2_model.py is placed in the libs/ directory."
            )
        encoder_dim = [64, 128, 256, 512]
        decoder_dim = [128, 64, 32, 16]
        self.encoder = timm.create_model(
            model_name='resnet34.a3_in1k',
            pretrained=pretrained,
            in_chans=3,
            num_classes=0,
            global_pool=''
        )
        self.decoder = MyCoordUnetDecoder(
            in_channel=encoder_dim[-1],
            skip_channel=encoder_dim[:-1][::-1] + [0],
            out_channel=decoder_dim,
            scale=[2, 2, 2, 2]
        )
        self.pixel = nn.Conv2d(decoder_dim[-1], 4, 1)

    def forward(self, image):
        encode = encode_with_resnet(self.encoder, image)
        last, _ = self.decoder(feature=encode[-1], skip=encode[:-1][::-1] + [None])
        return self.pixel(last)