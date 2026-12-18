"""1x1 max-pooling with stride 2 and padding "SAME" (the shortcut of some ResNet blocks) needs a negative padding for inputs
of even size: ONNX Runtime accepts it on Intel/AMD processors but not on ARM (Apple chips). With a 1x1 kernel, "VALID" gives
exactly the same output, so those nodes are changed to VALID. Usage: python fix_pose_onnx.py pose.onnx (overwritten)."""
import sys, onnx
m = onnx.load(sys.argv[1]); n_fixed = 0
for n in m.graph.node:
    a = {x.name: x for x in n.attribute}
    if n.op_type == "MaxPool" and list(a["kernel_shape"].ints) == [1, 1] and a.get("auto_pad") is not None and a["auto_pad"].s == b"SAME_UPPER":
        a["auto_pad"].s = b"VALID"; n_fixed += 1
onnx.checker.check_model(m); onnx.save(m, sys.argv[1]); print(n_fixed, "MaxPool nodes changed to VALID")
