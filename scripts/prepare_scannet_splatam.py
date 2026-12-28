"""ScanNet .sens -> the layout SplaTAM's ScannetDataset reads (datasets/gradslam_datasets/scannet.py), same as the
official ScanNet SensReader export: OUT/color/%d.jpg (raw 1296x968 JPEG bytes, unchanged), OUT/depth/%d.png (uint16 mm,
640x480), OUT/pose/%d.txt (camera-to-world 4x4), OUT/intrinsic/intrinsic_{color,depth}.txt.
usage: python scripts/prepare_scannet_splatam.py SCENE.sens OUT"""
import os, struct, sys, zlib

import cv2
import numpy as np


def main(sens, out):
    for d in ("color", "depth", "pose", "intrinsic"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    with open(sens, "rb") as f:
        assert struct.unpack("I", f.read(4))[0] == 4
        n = struct.unpack("Q", f.read(8))[0]
        f.read(n)
        mats = [np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4).copy() for _ in range(4)]
        ccomp, dcomp = struct.unpack("ii", f.read(8))
        cw, ch, dw, dh = struct.unpack("IIII", f.read(16))
        f.read(4)
        nf = struct.unpack("Q", f.read(8))[0]
        assert ccomp == 2 and dcomp == 1, (ccomp, dcomp)            # jpeg, zlib_ushort
        np.savetxt(os.path.join(out, "intrinsic", "intrinsic_color.txt"), mats[0])
        np.savetxt(os.path.join(out, "intrinsic", "intrinsic_depth.txt"), mats[2])
        bad = 0
        for i in range(nf):
            pose = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4).copy()
            f.read(16)
            cs, ds = struct.unpack("QQ", f.read(16))
            cb, db = f.read(cs), f.read(ds)
            bad += int(not np.all(np.isfinite(pose)))
            open(os.path.join(out, "color", f"{i}.jpg"), "wb").write(cb)
            dep = np.frombuffer(zlib.decompress(db), dtype=np.uint16).reshape(dh, dw)
            cv2.imwrite(os.path.join(out, "depth", f"{i}.png"), dep)
            np.savetxt(os.path.join(out, "pose", f"{i}.txt"), pose)
    print(f"frames {nf} color {cw}x{ch} depth {dw}x{dh} invalid_pose {bad}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
