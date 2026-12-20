#!/bin/bash
# Ubuntu / Debian package from dist/RatPoseID (made by PyInstaller). Usage: build_deb.sh <version> <output.deb>
set -e
v=$1; out=$2; r=$(mktemp -d)
mkdir -p "$r/DEBIAN" "$r/opt" "$r/usr/bin" "$r/usr/share/applications" "$r/usr/share/icons/hicolor/512x512/apps"
cp -r dist/RatPoseID "$r/opt/RatPoseID"; ln -s /opt/RatPoseID/RatPoseID "$r/usr/bin/ratposeid"
python3 -c "from PIL import Image; Image.open('icon.png').resize((512, 512)).save('$r/usr/share/icons/hicolor/512x512/apps/ratposeid.png')"
cat > "$r/usr/share/applications/ratposeid.desktop" <<D
[Desktop Entry]
Type=Application
Name=RatPoseID
Comment=Classify rat behavior in videos and measure distance moved
Comment[es]=Clasifica la conducta de ratas en videos y mide la distancia recorrida
Comment[pt]=Classifica o comportamento de ratos em vídeos e mede a distância percorrida
Exec=/opt/RatPoseID/RatPoseID
Icon=ratposeid
Terminal=false
Categories=Science;Education;
D
cat > "$r/DEBIAN/control" <<D
Package: ratposeid
Version: $v
Architecture: amd64
Maintainer: Marcelo Araya-Salas <noreply@github.com>
Installed-Size: $(du -sk "$r/opt" | cut -f1)
Depends: libc6 (>= 2.35), libx11-6, libxext6
Recommends: libxft2, fonts-dejavu-core
Section: science
Priority: optional
Homepage: https://marce10.github.io/RatPoseID/
Description: Rat behavior classification from top-view videos
 Tracks 14 body points, classifies locomotion, grooming, immobility, rearing and resting, and measures distance moved.
D
chmod -R u+rwX,go+rX,go-w "$r"
dpkg-deb -Zxz --root-owner-group --build "$r" "$out"
