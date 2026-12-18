<p align="center"><img src="app/logo.png" alt="RatPoseID" width="380"></p>

# RatPoseID

Classification of rat behavior in videos filmed from above: **locomotion, grooming, immobility, rearing and resting**, and the
**distance moved**. RatPoseID is a free program for Windows, Mac and Ubuntu that works offline. The interface is in Spanish,
English and Portuguese.

![RatPoseID](app/captura_interfaz.png)

## Install

| Computer | Installer |
|---|---|
| Windows 10/11 | [RatPoseID_instalador.exe](https://github.com/maRce10/RatPoseID/releases/latest/download/RatPoseID_instalador.exe) |
| Mac with Apple chip (M1 or later) | [RatPoseID_mac_apple_silicon.dmg](https://github.com/maRce10/RatPoseID/releases/latest/download/RatPoseID_mac_apple_silicon.dmg) |
| Mac with Intel processor | [RatPoseID_mac_intel.dmg](https://github.com/maRce10/RatPoseID/releases/latest/download/RatPoseID_mac_intel.dmg) |
| Ubuntu 22.04 or later | [RatPoseID_ubuntu_amd64.deb](https://github.com/maRce10/RatPoseID/releases/latest/download/RatPoseID_ubuntu_amd64.deb) |

The installers are not digitally signed, so Windows and macOS show a warning the first time. The
[installation steps](https://marce10.github.io/RatPoseID/#installation) explain how to continue.

## How it works

1. **Body points.** 14 points of the body (nose, ears, spine, hips and tail) are tracked in every frame with a DeepLabCut
   model (ResNet-50), converted to run without DeepLabCut. Its output is the same as DeepLabCut's.
2. **Description of each moment.** Every 1/6 s, a 1.5-s window is described with the body points (posture, movement and
   their context over several seconds), the silhouette of the rat and an image network (DINOv2) applied to the rat and to
   its movement.
3. **Behavior.** Decision trees give the probability of each behavior, and a smoothing step (hidden Markov model) turns
   them into a sequence of behaviors.
4. **Distance.** The path of the centre of the rat, in centimeters if the arena is calibrated (a line of known length, or
   the four corners of the floor; once for all videos or once per video).

## Contents

| Folder | Content |
|---|---|
| `app/` | desktop program (interface, installer scripts) |
| `engine/` | analysis engine (tracking, features, classification, results) and the texts in three languages |
| `build_models/` | how the model files were made: export of DeepLabCut and DINOv2 to ONNX, training of the classifier |
| `tests/` | checks of the translations and comparison with the research pipeline |
| `website/` | Quarto website: installation, manual, model and performance |

The model files (about 430 MB) are not in the repository: they are in the release
[models-v1](https://github.com/maRce10/RatPoseID/releases/tag/models-v1). GitHub Actions builds and tests the installers and
publishes them as a release (`.github/workflows/build.yml`).

Website: <https://marce10.github.io/RatPoseID/>. This repository only has the software and the model it uses. The research
behind it (labelled videos and comparison of models) is in
[rat_behavior_classification](https://github.com/maRce10/rat_behavior_classification) and its
[site](https://marce10.github.io/rat_behavior_classification/). The body-point model and the first version of the classifier
were developed in the lab by Laura Montes.

Developed at the Centro de Investigación en Neurociencias, Universidad de Costa Rica.
