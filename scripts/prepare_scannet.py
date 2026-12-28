"""Convert a ScanNet .sens file to the Replica layout that the Replica loader of MonoGS reads.

Protocol (NICE-SLAM / SplaTAM style): color 1296x968 -> resized to the depth size 640x480 (cv2 INTER_AREA),
then `--crop` px removed on every side of color and depth; intrinsics = intrinsic_depth of the .sens, principal
point shifted by the crop. Depth: uint16 mm (depth_shift 1000), unchanged values.

Output:  OUT/results/frame%06d.jpg, OUT/results/depth%06d.png, OUT/traj.txt (camera-to-world 4x4 per line),
         OUT/scannet_meta.json (intrinsics, sizes, invalid-pose frames).
usage:   python -I scripts/prepare_scannet.py SCENE.sens OUT [--crop 10] [--info]
"""
import argparse, json, os, struct, sys, zlib

import cv2
import numpy as np


def read_header(f):
    version = struct.unpack("I", f.read(4))[0]
    assert version == 4, f"unsupported .sens version {version}"
    n = struct.unpack("Q", f.read(8))[0]
    sensor = f.read(n).decode()
    mats = [np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4).copy() for _ in range(4)]
    ccomp, dcomp = struct.unpack("ii", f.read(8))
    cw, ch, dw, dh = struct.unpack("IIII", f.read(16))
    shift = struct.unpack("f", f.read(4))[0]
    nf = struct.unpack("Q", f.read(8))[0]
    return dict(sensor=sensor, K_color=mats[0], K_depth=mats[2], ccomp=ccomp, dcomp=dcomp,
                cw=cw, ch=ch, dw=dw, dh=dh, depth_shift=shift, n_frames=nf)


def frames(f, h):
    for _ in range(h["n_frames"]):
        pose = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4).copy()
        f.read(16)  # timestamps color, depth
        cs, ds = struct.unpack("QQ", f.read(16))
        yield pose, f.read(cs), f.read(ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sens")
    ap.add_argument("out")
    ap.add_argument("--crop", type=int, default=10)
    ap.add_argument("--info", action="store_true", help="only print header and invalid-pose frames")
    a = ap.parse_args()
    with open(a.sens, "rb") as f:
        h = read_header(f)
        assert h["dcomp"] == 1, "depth compression must be zlib_ushort"  # 1 = zlib
        print({k: v for k, v in h.items() if not k.startswith("K_")}, file=sys.stderr)
        res = os.path.join(a.out, "results")
        if not a.info:
            os.makedirs(res, exist_ok=True)
        c, dw, dh = a.crop, h["dw"], h["dh"]
        invalid, lines = [], []
        for i, (pose, cbytes, dbytes) in enumerate(frames(f, h)):
            if not np.all(np.isfinite(pose)):
                invalid.append(i)
            lines.append(" ".join(f"{v:.9g}" for v in pose.reshape(-1)))
            if a.info:
                continue
            col = cv2.imdecode(np.frombuffer(cbytes, np.uint8), cv2.IMREAD_COLOR)
            col = cv2.resize(col, (dw, dh), interpolation=cv2.INTER_AREA)[c:dh - c, c:dw - c]
            dep = np.frombuffer(zlib.decompress(dbytes), dtype=np.uint16).reshape(dh, dw)[c:dh - c, c:dw - c]
            cv2.imwrite(os.path.join(res, f"frame{i:06d}.jpg"), col, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(os.path.join(res, f"depth{i:06d}.png"), dep)
    K = h["K_depth"]
    meta = dict(source=os.path.basename(a.sens), n_frames=h["n_frames"], crop=c, width=dw - 2 * c, height=dh - 2 * c,
                fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]) - c, cy=float(K[1, 2]) - c,
                depth_scale=float(h["depth_shift"]), invalid_pose_frames=invalid,
                color_src=[h["cw"], h["ch"]], depth_src=[dw, dh])
    print(json.dumps(meta), file=sys.stderr)
    if not a.info:
        open(os.path.join(a.out, "traj.txt"), "w").write("\n".join(lines) + "\n")
        json.dump(meta, open(os.path.join(a.out, "scannet_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
