"""Exports the DeepLabCut (TensorFlow, ResNet-50) pose model to ONNX, so the program needs no DeepLabCut or TensorFlow.
Run with the DeepLabCut environment (deeplabcut 2.3, tensorflow 2.10, tf2onnx):
    python export_pose.py <dlc project folder> <output .onnx>
then: python fix_pose_onnx.py <output .onnx> (needed on Apple chips)
Outputs of the ONNX model: part_prob (batch, h/8, w/8, 14) and locref (batch, h/8, w/8, 28, not yet multiplied by locref_stdev)."""
import os, sys, glob
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf, tf2onnx
from deeplabcut.pose_estimation_tensorflow.config import load_config
from deeplabcut.pose_estimation_tensorflow.nnets.factory import PoseNetFactory
proj, out = sys.argv[1], sys.argv[2]
d = glob.glob(os.path.join(proj, "dlc-models/iteration-0/*/"))[0]
cfg = load_config(os.path.join(d, "test/pose_cfg.yaml"))
snap = sorted(glob.glob(os.path.join(d, "train/snapshot-*.index")), key=lambda f: int(f.split("-")[-1].split(".")[0]))[-1][:-6]
print("snapshot", snap)
cfg["init_weights"] = snap; cfg["batch_size"] = None
tf.compat.v1.disable_eager_execution(); tf.compat.v1.reset_default_graph()
inp = tf.compat.v1.placeholder(tf.float32, shape=[None, None, None, 3], name="image")
heads = PoseNetFactory.create(cfg).test(inp)
pp = tf.identity(heads["part_prob"], name="part_prob"); lr = tf.identity(heads["locref"], name="locref")
sess = tf.compat.v1.Session(); tf.compat.v1.train.Saver().restore(sess, snap)
gd = tf.compat.v1.graph_util.convert_variables_to_constants(sess, sess.graph.as_graph_def(), ["part_prob", "locref"])
tf2onnx.convert.from_graph_def(gd, input_names=["image:0"], output_names=["part_prob:0", "locref:0"], opset=17, output_path=out)
print("saved", out, "stride", cfg["stride"], "locref_stdev", cfg["locref_stdev"], "joints", cfg["all_joints_names"])
