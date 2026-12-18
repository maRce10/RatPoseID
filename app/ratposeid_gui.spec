# PyInstaller spec of RatPoseID (Windows and Ubuntu: folder dist/RatPoseID; macOS: also dist/RatPoseID.app)
import os, re, sys
eng = os.path.join("..", "engine")
version = re.search(r'^VERSION = "(.+)"', open("ratposeid_gui.py", encoding="utf-8").read(), re.M).group(1)
mods = ["analyze", "pose", "vision", "features", "classify", "v06", "i18n"]
a = Analysis(["ratposeid_gui.py"], pathex=[eng],
             datas=[(os.path.join(eng, "translations.json"), "."), ("icon.png", "."), ("logo.png", "."), ("logo_small.png", "."), ("suwo_lab.png", "."), ("models", "models")],
             hiddenimports=mods + ["scipy.signal", "scipy.ndimage", "openpyxl", "sklearn.ensemble._hist_gradient_boosting.gradient_boosting", "PIL.ImageTk"],
             excludes=["torch", "torchvision", "tensorflow", "matplotlib", "IPython", "jupyter", "notebook"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="RatPoseID", console=False, icon="icon.png")
coll = COLLECT(exe, a.binaries, a.datas, name="RatPoseID")
if sys.platform == "darwin":
    app = BUNDLE(coll, name="RatPoseID.app", icon="icon.png", bundle_identifier="cr.ac.ucr.ratposeid", version=version,
                 info_plist={"NSHighResolutionCapable": True, "CFBundleLocalizations": ["es", "en", "pt"]})
