"""
build_contact_sdf_video.py — ConTrack-style MANO hand -> object contact labels.

Pipeline:
    DexYCB pose_m + subject betas
    -> manopth MANO hand mesh (778 vertices)
    -> transform hand vertices to object frame
    -> closest point + signed distance to the closed YCB mesh
    -> contact hand vertices with signed distance <= 4 mm
    -> nearest object surface points in object-local coordinates
    -> per-finger contact point sets + video

Usage:
    .venv/Scripts/python.exe tools/build_contact_sdf_video.py
    .venv/Scripts/python.exe tools/build_contact_sdf_video.py --smoke
"""

from __future__ import annotations

import argparse
import inspect
import json
import pickle
import re
from pathlib import Path

# chumpy (official MANO pkl) predates Python 3.11.
inspect.getargspec = inspect.getfullargspec  # type: ignore[attr-defined]

import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw, ImageFont

from manopth.manolayer import ManoLayer

import sys

# Shared DexYCB helpers live here; keep existing call sites explicit.
base = sys.modules[__name__]


ROOT = Path(__file__).resolve().parents[1]
SEQ = ROOT / "data/raw/dexycb_20200709_150906/20200709-subject-01/20200709_150906"
CAM = "932122060861"
MESH = ROOT / "data/raw/models/024_bowl/google_16k/textured.obj"
INTR_PATH = ROOT / "data/raw/calibration/calibration/intrinsics/932122060861_640x480.yml"
MANO_DIR = ROOT / "mano_v1_2/models"
BETAS_YML = ROOT / "data/raw/calibration/calibration/mano_20200709_140042_subject-01_right/mano.yml"
OUT = ROOT / "data/processed/dexycb_20200709_150906"
VIDEO = ROOT / "docs/videos/dexycb_20200709_150906_contact_sdf.mp4"
GOAL_TEXT = "pick up the bowl"
CONTACT_THRESHOLD_M = 0.004
FONT = ImageFont.load_default()

YCB_NAMES = {
    1: "002_master_chef_can", 2: "003_cracker_box", 3: "004_sugar_box",
    4: "005_tomato_soup_can", 5: "006_mustard_bottle", 6: "007_tuna_fish_can",
    7: "008_pudding_box", 8: "009_gelatin_box", 9: "010_potted_meat_can",
    10: "011_banana", 11: "019_pitcher_base", 12: "021_bleach_cleanser",
    13: "024_bowl", 14: "025_mug", 15: "035_power_drill", 16: "036_wood_block",
    17: "037_scissors", 18: "040_large_marker", 19: "051_large_clamp",
    20: "052_extra_large_clamp", 21: "061_foam_brick",
}
FINGERS = {
    "thumb": tuple(range(1, 5)), "index": tuple(range(5, 9)),
    "middle": tuple(range(9, 13)), "ring": tuple(range(13, 17)),
    "pinky": tuple(range(17, 21)),
}
FINGER_NAMES = list(FINGERS)


def frame_files(cam_dir: Path) -> list[Path]:
    files = sorted(cam_dir.glob("labels_*.npz"), key=lambda p: int(p.stem.split("_")[-1]))
    if not files:
        raise FileNotFoundError(f"no labels in {cam_dir}")
    return files


def load_intrinsics(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8")
    values = {}
    for key in ("fx", "fy", "ppx", "ppy"):
        match = re.search(rf"^\s*{key}:\s*([0-9.eE+\-]+)", text, re.MULTILINE)
        if not match:
            raise ValueError(f"intrinsics missing {key}: {path}")
        values[key] = float(match.group(1))
    return values


def project(point_cam: np.ndarray, intr: dict[str, float]) -> tuple[float, float]:
    z = max(float(point_cam[2]), 1e-6)
    return intr["fx"] * point_cam[0] / z + intr["ppx"], intr["fy"] * point_cam[1] / z + intr["ppy"]


def bbox_from_mask(seg: np.ndarray, obj_id: int) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(seg == obj_id)
    return None if len(xs) == 0 else (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def load_betas(path: Path) -> np.ndarray:
    vals = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("- "):
            vals.append(float(line[2:]))
    if len(vals) != 10:
        raise ValueError(f"expected 10 betas, got {len(vals)}")
    return np.asarray(vals, dtype=np.float32)


def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = []
    faces = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            face = [int(x.split("/")[0]) - 1 for x in line.split()[1:]]
            if len(face) >= 3:
                faces.append(face[:3])
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        raise ValueError(f"bad OBJ: {path}")
    # Drop degenerate faces (YCB mesh contains a handful of zero-area faces).
    area = np.linalg.norm(
        np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1
    ) / 2.0
    f = f[area > 1e-12]
    # Make normals consistently outward for the signed distance.
    tri = v[f]
    vol = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)
    if vol < 0:
        f = f[:, ::-1].copy()
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return v, f, n


def _edge_qd(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ab = b - a
    denom = np.maximum((ab * ab).sum(axis=-1), 1e-12)
    t = np.clip(((p - a) * ab).sum(axis=-1) / denom, 0.0, 1.0)
    q = a + t[..., None] * ab
    return q, ((p - q) ** 2).sum(axis=-1)


def closest_points_on_mesh(
    points: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    max_candidates: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest point on a triangle mesh using a KD-tree candidate shortlist.

    The exact point-to-triangle geometry is evaluated for the nearest
    max_candidates triangles; this is much faster than all-face brute force
    while remaining exact for the shortlisted triangles.
    """
    tri = np.ascontiguousarray(verts[faces])
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a
    normals = np.cross(ab, ac)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    centroids = tri.mean(axis=1)
    k = min(max_candidates, len(tri))
    _, cand = cKDTree(centroids).query(points, k=k)
    cand = np.asarray(cand)
    if cand.ndim == 1:
        cand = cand[:, None]
    tri_c = tri[cand]  # P,K,3,3
    n_c = normals[cand]  # P,K,3
    p = points[:, None, :]
    a_c, b_c, c_c = tri_c[:, :, 0], tri_c[:, :, 1], tri_c[:, :, 2]
    ab_c, ac_c = b_c - a_c, c_c - a_c

    q_ab, d_ab = _edge_qd(p, a_c, b_c)
    q_bc, d_bc = _edge_qd(p, b_c, c_c)
    q_ca, d_ca = _edge_qd(p, c_c, a_c)
    denom = ((p - a_c) * n_c).sum(axis=-1)
    q_pl = p - denom[..., None] * n_c
    ap = q_pl - a_c
    d20 = (ap * ab_c).sum(axis=-1)
    d21 = (ap * ac_c).sum(axis=-1)
    d00 = (ab_c * ab_c).sum(axis=-1)
    d01 = (ab_c * ac_c).sum(axis=-1)
    d11 = (ac_c * ac_c).sum(axis=-1)
    den2 = np.maximum(d00 * d11 - d01 * d01, 1e-12)
    u = (d11 * d20 - d01 * d21) / den2
    v = (d00 * d21 - d01 * d20) / den2
    inside = (u >= 0) & (v >= 0) & (u + v <= 1)
    d_pl = np.where(inside, np.abs(denom), np.inf)

    best_d = d_ab
    best_q = q_ab
    for qc, dc in ((q_bc, d_bc), (q_ca, d_ca), (q_pl, d_pl)):
        take = dc < best_d
        best_d = np.where(take, dc, best_d)
        best_q = np.where(take[..., None], qc, best_q)
    kbest = np.argmin(best_d, axis=1)
    rows = np.arange(len(points))
    dist = np.sqrt(best_d[rows, kbest])
    q = best_q[rows, kbest]
    tri_idx = cand[rows, kbest]
    side = ((points - q) * normals[tri_idx]).sum(axis=1)
    return dist * np.sign(side), q, tri_idx


def _segments(joints: np.ndarray, ids: tuple[int, ...]) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(joints[ids[k]], joints[ids[k + 1]]) for k in range(len(ids) - 1)]


def assign_fingers(hand_verts: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """Assign each hand vertex to the nearest finger polyline."""
    d = np.full((len(hand_verts), 5), np.inf)
    for fi, name in enumerate(base.FINGER_NAMES):
        for a, b in _segments(joints, base.FINGERS[name]):
            ab = b - a
            t = np.clip(((hand_verts - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
            q = a + t[:, None] * ab
            d[:, fi] = np.minimum(d[:, fi], np.linalg.norm(hand_verts - q, axis=1))
    return np.argmin(d, axis=1).astype(np.int8)


def load_mano(mano_dir: Path) -> ManoLayer:
    return ManoLayer(
        flat_hand_mean=False, ncomps=45, side="right",
        mano_root=str(mano_dir), use_pca=True,
    )


def hand_for_frame(
    mano: ManoLayer, pose_m: np.ndarray, betas: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        v_mm, j_mm = mano(
            torch.tensor(pose_m[:48])[None],
            torch.tensor(betas)[None],
            torch.tensor(pose_m[48:51])[None],
        )
    return v_mm[0].numpy() / 1000.0, j_mm[0].numpy() / 1000.0


def annotate_frames(
    contact_threshold_m: float,
) -> dict:
    meta = yaml.safe_load((SEQ / "meta.yml").read_text(encoding="utf-8"))
    obj_id = int(meta["ycb_ids"][meta["ycb_grasp_ind"]])
    z0 = np.load(SEQ / CAM / "labels_000000.npz")
    n = len(sorted((SEQ / CAM).glob("labels_*.npz")))
    obj_v, obj_f, _ = load_obj(MESH)
    betas = load_betas(BETAS_YML)
    mano = load_mano(MANO_DIR)
    faces = mano.th_faces.detach().cpu().numpy().astype(np.int32)

    hand_v = np.full((n, 778, 3), np.nan, dtype=np.float64)
    hand_j = np.full((n, 21, 3), np.nan, dtype=np.float64)
    hand_valid = np.zeros(n, dtype=bool)
    sdf = np.full((n, 778), np.nan, dtype=np.float64)
    contact_mask = np.zeros((n, 778), dtype=bool)
    finger_id = np.full((n, 778), -1, dtype=np.int8)
    q_obj_all = np.full((n, 778, 3), np.nan, dtype=np.float64)
    segs = []
    poses = np.full((n, 4, 4), np.nan, dtype=np.float64)

    for i in range(n):
        z = np.load(SEQ / CAM / f"labels_{i:06d}.npz")
        segs.append(z["seg"])
        poses[i, :3, :] = z["pose_y"][meta["ycb_grasp_ind"]]
        pose_m = z["pose_m"][0].astype(np.float32)
        if np.all(pose_m == 0) or np.all(z["joint_3d"] == -1):
            continue
        hv, hj = hand_for_frame(mano, pose_m, betas)
        hand_v[i], hand_j[i], hand_valid[i] = hv, hj, True
        R, t = poses[i, :3, :3], poses[i, :3, 3]
        hv_obj = (hv - t) @ R
        sd, q_obj, _ = closest_points_on_mesh(hv_obj, obj_v, obj_f)
        sdf[i] = sd
        q_obj_all[i] = q_obj
        contact_mask[i] = sd <= contact_threshold_m
        finger_id[i] = assign_fingers(hv, hj)

    # Per-finger padded contact points.
    counts = np.zeros((n, 5), dtype=np.int32)
    points_by_frame: list[list[list[np.ndarray]]] = []
    handidx_by_frame: list[list[list[int]]] = []
    sdf_by_frame: list[list[list[float]]] = []
    for i in range(n):
        lists = [[] for _ in range(5)]
        idxs = [[] for _ in range(5)]
        sds = [[] for _ in range(5)]
        if hand_valid[i]:
            for j in np.flatnonzero(contact_mask[i]):
                f = int(finger_id[i, j])
                lists[f].append(q_obj_all[i, j])
                idxs[f].append(int(j))
                sds[f].append(float(sdf[i, j]))
        for f in range(5):
            counts[i, f] = len(lists[f])
        points_by_frame.append(lists)
        handidx_by_frame.append(idxs)
        sdf_by_frame.append(sds)
    maxc = max((len(x) for frame in points_by_frame for x in frame), default=1)
    maxc = max(1, maxc)
    contact_points = np.full((n, 5, maxc, 3), np.nan)
    contact_hand_idx = np.full((n, 5, maxc), -1, dtype=np.int32)
    contact_sdf = np.full((n, 5, maxc), np.nan)
    for i, frame in enumerate(points_by_frame):
        for f, pts in enumerate(frame):
            if pts:
                contact_points[i, f, :len(pts)] = np.asarray(pts)
                contact_hand_idx[i, f, :len(pts)] = np.asarray(handidx_by_frame[i][f])
                contact_sdf[i, f, :len(pts)] = np.asarray(sdf_by_frame[i][f])

    return {
        "n": n, "obj_id": obj_id, "meta": meta, "obj_v": obj_v, "obj_f": obj_f,
        "hand_v": hand_v, "hand_j": hand_j, "hand_valid": hand_valid,
        "hand_faces": faces, "sdf": sdf, "contact_mask": contact_mask,
        "finger_id": finger_id, "contact_points_obj": contact_points,
        "contact_hand_idx": contact_hand_idx, "contact_sdf": contact_sdf,
        "counts": counts, "q_obj_all": q_obj_all, "segs": segs, "poses": poses,
    }


def render_frame(rgb_path: Path, rec: dict, i: int, intr: dict, obj_id: int) -> Image.Image:
    img = Image.open(rgb_path).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    seg = rec["segs"][i]
    bb = base.bbox_from_mask(seg, obj_id)
    if bb:
        draw.rectangle(bb, outline=(255, 190, 0, 255), width=2)
    # Object centroid trail.
    trail = []
    for j in range(max(0, i - 24), i + 1):
        ys, xs = np.where(rec["segs"][j] == obj_id)
        if len(xs):
            trail.append((float(xs.mean()), float(ys.mean())))
    if len(trail) >= 2:
        draw.line(trail, fill=(255, 120, 0, 150), width=2)

    if rec["hand_valid"][i]:
        hv = rec["hand_v"][i]
        uv = np.stack([
            intr["fx"] * hv[:, 0] / hv[:, 2] + intr["ppx"],
            intr["fy"] * hv[:, 1] / hv[:, 2] + intr["ppy"],
        ], axis=1)
        for x, y in uv:
            if 0 <= x < w and 0 <= y < h:
                draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(0, 140, 255, 80))
        for j in np.flatnonzero(rec["contact_mask"][i]):
            x, y = uv[j]
            if 0 <= x < w and 0 <= y < h:
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 40, 40, 230))
        # Object-side contact points.
        R, t = rec["poses"][i, :3, :3], rec["poses"][i, :3, 3]
        for f in range(5):
            for q in rec["contact_points_obj"][i, f, :rec["counts"][i, f]]:
                pc = R @ q + t
                x, y = base.project(pc, intr)
                if 0 <= x < w and 0 <= y < h:
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=(255, 230, 0, 240), width=2)
    lines = [f"{i:03d}  goal: {GOAL_TEXT}",
             f"object: {base.YCB_NAMES.get(obj_id, obj_id)}  hand: {'valid' if rec['hand_valid'][i] else 'MISSING'}"]
    if rec["hand_valid"][i]:
        sd = rec["sdf"][i]
        lines.append(f"contacts: {int(rec['contact_mask'][i].sum())}  "
                     f"min sdf: {np.nanmin(sd)*1000:.1f} mm  "
                     f"neg: {int((sd < 0).sum())}")
        lines.append("fingers: " + " ".join(
            f"{n}:{int(rec['counts'][i, f])}" for f, n in enumerate(base.FINGER_NAMES)
        ))
    panel_h = 12 + 12 * len(lines)
    draw.rectangle((8, 8, min(w - 8, 610), 8 + panel_h), fill=(0, 0, 0, 165))
    for k, line in enumerate(lines):
        draw.text((14, 12 + 12 * k), line, fill=(255, 255, 255, 255), font=FONT)
    return img


def save_labels(path: Path, rec: dict, threshold: float) -> None:
    np.savez_compressed(
        path,
        frame_ids=np.arange(rec["n"], dtype=np.int32),
        object_pose_cam=rec["poses"],
        hand_vertices_cam=rec["hand_v"],
        hand_joints_cam=rec["hand_j"],
        hand_faces=rec["hand_faces"],
        hand_valid=rec["hand_valid"],
        signed_distance_m=rec["sdf"],
        contact_mask=rec["contact_mask"],
        contact_finger_id=rec["finger_id"],
        contact_points_obj=rec["contact_points_obj"],
        contact_hand_vertex_idx=rec["contact_hand_idx"],
        contact_signed_distance_m=rec["contact_sdf"],
        contact_counts=rec["counts"],
        goal_text=np.asarray(GOAL_TEXT),
        contact_threshold_m=np.asarray(threshold),
        finger_names=np.asarray(base.FINGER_NAMES),
        ycb_ids=np.asarray(rec["meta"]["ycb_ids"]),
        grasp_index=np.asarray(rec["meta"]["ycb_grasp_ind"]),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    rec = annotate_frames(CONTACT_THRESHOLD_M)
    if args.smoke:
        # annotate_frames is already cheap; smoke just makes a short video.
        n = min(8, rec["n"])
    else:
        n = rec["n"]
    OUT.mkdir(parents=True, exist_ok=True)
    labels_path = OUT / "labels_contact_sdf.npz"
    save_labels(labels_path, rec, CONTACT_THRESHOLD_M)
    summary = {
        "sequence": SEQ.name, "camera": CAM, "frames": rec["n"],
        "object_ycb_id": rec["obj_id"], "goal_text": GOAL_TEXT,
        "contact_threshold_m": CONTACT_THRESHOLD_M,
        "hand_valid_frames": int(rec["hand_valid"].sum()),
        "hand_invalid_frames": np.flatnonzero(~rec["hand_valid"]).tolist(),
        "contact_frames": int((rec["contact_mask"].sum(axis=1) > 0).sum()),
        "contact_vertices_total": int(rec["contact_mask"].sum()),
        "contact_vertices_by_finger": {
            n: int(rec["counts"][:, f].sum()) for f, n in enumerate(base.FINGER_NAMES)
        },
        "sdf_mm": {
            "min": round(float(np.nanmin(rec["sdf"]) * 1000), 3),
            "median": round(float(np.nanmedian(rec["sdf"]) * 1000), 3),
            "max": round(float(np.nanmax(rec["sdf"]) * 1000), 3),
            "negative_vertices": int((rec["sdf"] < 0).sum()),
        },
        "labels_file": str(labels_path),
        "video_file": str(VIDEO),
    }
    (OUT / "summary_contact_sdf.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    intr = base.load_intrinsics(INTR_PATH)
    frames_dir = OUT / "contact_sdf_frames"
    frames_dir.mkdir(exist_ok=True)
    for i in range(n):
        img = render_frame(SEQ / CAM / f"color_{i:06d}.jpg", rec, i, intr, rec["obj_id"])
        img.save(frames_dir / f"frame_{i:04d}.png")
    import subprocess
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-framerate", "10",
        "-i", str(frames_dir / "frame_%04d.png"), "-c:v", "libx264",
        "-pix_fmt", "yuv420p", str(VIDEO),
    ], check=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
