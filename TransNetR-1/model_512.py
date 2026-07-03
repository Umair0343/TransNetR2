
# 512x512 variant of model.py.
# ONLY change vs model.py: the two residual_transformer_block `dim`s, because the
# transformer's d_model is tied to the spatial size (dim == (h*w)/patch_size**2):
#   512 input -> r1 runs @64^2 -> 64^2/16 = 256  (was 64  at 256 input)
#              -> r2 runs @128^2 -> 128^2/16 = 1024 (was 256 at 256 input)
# Everything else (encoder, fuse1/fuse2 conditioning, decoder, classifier) is unchanged.

import torch
import torch.nn as nn
from resnet import resnet50, resnet34

class Conv2D(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3, padding=1, stride=1, dilation=1, bias=True, act=True):
        super().__init__()

        self.act = act
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size, padding=padding, dilation=dilation, stride=stride, bias=bias),
            nn.BatchNorm2d(out_c)
        )
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, x):
        x = self.conv(x)
        if self.act == True:
            x = self.relu(x)
        return x

class residual_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c)
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=1, padding=0),
            nn.BatchNorm2d(out_c)
        )
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, inputs):
        x = self.conv(inputs)
        s = self.shortcut(inputs)
        return self.relu(x + s)

class residual_transformer_block(nn.Module):
    def __init__(self, in_c, out_c, patch_size=4, num_heads=4, num_layers=2, dim=None):
        super().__init__()

        self.ps = patch_size
        self.c1 = Conv2D(in_c, out_c)

        encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=num_heads)
        self.te = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.c2 = Conv2D(out_c, out_c, kernel_size=1, padding=0, act=False)
        self.c3 = Conv2D(in_c, out_c, kernel_size=1, padding=0, act=False)
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.r1 = residual_block(out_c, out_c)

    def forward(self, inputs):
        x = self.c1(inputs)

        b, c, h, w = x.shape
        num_patches = (h*w)//(self.ps**2)
        x = torch.reshape(x, (b, (self.ps**2)*c, num_patches))
        x = self.te(x)
        x = torch.reshape(x, (b, c, h, w))

        x = self.c2(x)
        s = self.c3(inputs)
        x = self.relu(x + s)
        x = self.r1(x)
        return x

class PromptCrossAttention(nn.Module):
    """Inject class + scale conditioning into an image feature map via cross-attention.

    Query = image features; Key/Value = o1, where
        o1 = conch_class_emb[task_id]   (frozen CONCH language prior, broadcast over tokens)
           + class_tokens[task_id]      (learnable, per class)
           + scale_tokens[scale_id]     (learnable, per scale)

    A zero-init gate makes the block start as identity, so training begins as the
    original TransNetR and learns how much conditioning to inject.
    Resolution-agnostic -> unchanged from the 256 model.
    """
    def __init__(self, feat_channels, num_classes=6, num_scales=4,
                 num_tokens=8, emb_dim=512, num_heads=8):
        super().__init__()

        # learnable token banks for THIS fusion stage
        self.class_tokens = nn.Parameter(torch.zeros(num_classes, num_tokens, emb_dim))
        self.scale_tokens = nn.Parameter(torch.zeros(num_scales, num_tokens, emb_dim))
        nn.init.trunc_normal_(self.class_tokens, std=0.02)
        nn.init.trunc_normal_(self.scale_tokens, std=0.02)

        self.q_proj   = nn.Conv2d(feat_channels, emb_dim, kernel_size=1)
        self.q_norm   = nn.LayerNorm(emb_dim)
        self.kv_norm  = nn.LayerNorm(emb_dim)
        self.attn     = nn.MultiheadAttention(emb_dim, num_heads, batch_first=True)
        self.out_proj = nn.Linear(emb_dim, feat_channels)
        self.gate     = nn.Parameter(torch.zeros(1))   # zero-init -> starts as identity

    def forward(self, feat, conch_class_emb, task_id, scale_id):
        b, c, h, w = feat.shape

        # o1 (Key/Value): [b, num_tokens, emb_dim]
        cls_emb = conch_class_emb[task_id].unsqueeze(1)              # [b, 1, emb_dim]
        o1 = self.class_tokens[task_id] + self.scale_tokens[scale_id] + cls_emb
        o1 = self.kv_norm(o1)

        # Query from image features: [b, h*w, emb_dim]
        q = self.q_proj(feat).flatten(2).transpose(1, 2)
        q = self.q_norm(q)

        a, _ = self.attn(q, o1, o1)                                 # [b, h*w, emb_dim]
        a = self.out_proj(a).transpose(1, 2).reshape(b, c, h, w)    # [b, c, h, w]
        return feat + self.gate.tanh() * a

class Model(nn.Module):
    def __init__(self, num_tokens=8, emb_dim=512, class_emb_path="class_embeddings.pt"):
        super().__init__()

        """ Encoder """
        backbone = resnet50()
        self.layer0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.layer1 = nn.Sequential(backbone.maxpool, backbone.layer1)
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.e1 = Conv2D(64, 64, kernel_size=1, padding=0)
        self.e2 = Conv2D(256, 64, kernel_size=1, padding=0)
        self.e3 = Conv2D(512, 64, kernel_size=1, padding=0)
        self.e4 = Conv2D(1024, 64, kernel_size=1, padding=0)

        """ CONCH class prior (frozen). Falls back to a random stub if the file is absent. """
        try:
            emb = torch.load(class_emb_path)                                   # [6, emb_dim]
        except FileNotFoundError:
            emb = torch.nn.functional.normalize(torch.randn(6, emb_dim), dim=1)
        self.register_buffer("conch_class_emb", emb)

        """ Decoder """
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

        # conditioning sits right before r1 and r2; each owns its learnable tokens
        self.fuse1 = PromptCrossAttention(64+64, num_tokens=num_tokens, emb_dim=emb_dim)
        self.r1 = residual_transformer_block(64+64, 64, dim=256)    # 512 input: r1 @64^2 -> 256 (was 64)

        self.fuse2 = PromptCrossAttention(64+64, num_tokens=num_tokens, emb_dim=emb_dim)
        self.r2 = residual_transformer_block(64+64, 64, dim=1024)   # 512 input: r2 @128^2 -> 1024 (was 256)

        self.r3 = residual_block(64+64, 64)

        """ Classifier """
        self.outputs = nn.Conv2d(64, 1, kernel_size=1, padding=0)

    def forward(self, inputs, task_id, scale_id):
        """ Encoder """
        x0 = inputs
        x1 = self.layer0(x0)    ## [-1, 64, h/2, w/2]
        x2 = self.layer1(x1)    ## [-1, 256, h/4, w/4]
        x3 = self.layer2(x2)    ## [-1, 512, h/8, w/8]
        x4 = self.layer3(x3)    ## [-1, 1024, h/16, w/16]

        e1 = self.e1(x1)
        e2 = self.e2(x2)
        e3 = self.e3(x3)
        e4 = self.e4(x4)

        """ Decoder """
        x = self.up(e4)
        x = torch.cat([x, e3], axis=1)
        x = self.fuse1(x, self.conch_class_emb, task_id, scale_id)
        x = self.r1(x)

        x = self.up(x)
        x = torch.cat([x, e2], axis=1)
        x = self.fuse2(x, self.conch_class_emb, task_id, scale_id)
        x = self.r2(x)

        x = self.up(x)
        x = torch.cat([x, e1], axis=1)
        x = self.r3(x)

        x = self.up(x)

        """ Classifier """
        outputs = self.outputs(x)
        return outputs

if __name__ == "__main__":
    x = torch.randn((2, 3, 512, 512))
    task_id  = torch.tensor([0, 5])         # DT, PTC
    scale_id = torch.tensor([1, 3])
    model = Model()
    y = model(x, task_id, scale_id)
    print(y.shape)                          # -> torch.Size([2, 1, 512, 512])
