"""Exports DINOv2 ViT-B/14 (frozen, self-supervised; Oquab et al. 2023, Apache 2.0) to ONNX: input image (batch, 3, 224, 224) already
normalized with the ImageNet mean and sd, output (batch, 1536) = CLS token and mean of the patch tokens.
Run with an environment that has torch: python export_dino.py <output .onnx>"""
import sys, torch
m = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").eval()
class W(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        o = s.m.forward_features(x); return torch.cat([o["x_norm_clstoken"], o["x_norm_patchtokens"].mean(1)], 1)
torch.onnx.export(W(m), torch.randn(2, 3, 224, 224), sys.argv[1], input_names=["image"], output_names=["embedding"],
                  dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=17, dynamo=False)
print("saved", sys.argv[1])
