import os
import csv
import math
from math import atan2, degrees
from collections import defaultdict

import cv2
import numpy as np
from lxml import etree
from svgpathtools import parse_path
import ezdxf


# =========================== 基础工具 ===========================
def normalize_hierarchy(h):
    if h is None:
        return None
    h = np.asarray(h)
    if h.ndim == 3 and h.shape[0] == 1:
        return h[0]
    if h.ndim == 3 and h.shape[1] == 1:
        return h[:, 0, :]
    if h.ndim == 2 and h.shape[1] == 4:
        return h
    print(f"[WARN] Unexpected hierarchy shape: {h.shape}, ignore hierarchy")
    return None


def parent_at(H, i):
    H = normalize_hierarchy(H)
    if H is None:
        return -1
    return int(H[i, 3]) if i < H.shape[0] else -1


def auto_threshold(gray, use_otsu=True, adaptive=False, block_size=31, C=5):
    if adaptive:
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, C
        )
    elif use_otsu:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    if np.mean(binary == 255) > 0.5:
        binary = cv2.bitwise_not(binary)
    return binary


def remove_small_components(binary, min_area=200):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = np.zeros_like(binary)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def morph_cleanup(binary, open_ks=3, close_ks=1):
    if open_ks and open_ks > 1:
        kernel = np.ones((open_ks, open_ks), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    if close_ks and close_ks > 1:
        kernel = np.ones((close_ks, close_ks), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return binary


def enhance_thin_strokes(gray, binary, canny_lo=60, canny_hi=160, edge_dilate=1):
    edges = cv2.Canny(gray, canny_lo, canny_hi)
    if edge_dilate and edge_dilate > 0:
        edges = cv2.dilate(edges, np.ones((edge_dilate, edge_dilate), np.uint8), 1)
    return cv2.bitwise_or(binary, edges)


def rdp_simplify(contour_xy, epsilon_px=2):
    return cv2.approxPolyDP(contour_xy.reshape(-1, 1, 2), epsilon=epsilon_px, closed=True)[:, 0, :]


def curvature_corners(contour_xy, window=3, angle_thresh_deg=20.0, nms_radius=3, max_keep=None):
    N = len(contour_xy)
    if N < 2 * window + 2:
        return np.array([], dtype=int)

    pts = contour_xy.astype(np.float32)
    angles = np.zeros(N, dtype=np.float32)

    for i in range(N):
        p_prev = pts[(i - window) % N]
        p_curr = pts[i]
        p_next = pts[(i + window) % N]
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        if np.linalg.norm(v1) < 1e-6 or np.linalg.norm(v2) < 1e-6:
            continue
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        dot = v1[0] * v2[0] + v1[1] * v2[1]
        angles[i] = abs(degrees(atan2(cross, dot)))

    candidates = np.where(angles >= angle_thresh_deg)[0]
    if candidates.size == 0:
        return np.array([], dtype=int)

    keep = []
    for idx in candidates:
        win = [(idx + k) % N for k in range(-nms_radius, nms_radius + 1)]
        if angles[idx] >= np.max(angles[win]) - 1e-6:
            keep.append(idx)

    keep = np.array(sorted(set(keep)), dtype=int)
    if max_keep is not None and len(keep) > max_keep:
        order = np.argsort(-angles[keep])
        keep = np.sort(keep[order[:max_keep]])
    return keep


def unify_with_rdp_and_curvature(contour_xy, epsilon_px, cur_window, cur_thresh, cur_nms,
                                 max_cur=None, min_points=3, use_curvature=True):
    N = len(contour_xy)
    if N <= min_points:
        return contour_xy.copy()

    rdp_pts = rdp_simplify(contour_xy, epsilon_px=epsilon_px)
    idx_rdp = set(np.argmin(np.sum((contour_xy[:, None, :] - rdp_pts[None, :, :]) ** 2, axis=2), axis=0).tolist())

    if use_curvature:
        idx_cur = set(curvature_corners(
            contour_xy,
            window=cur_window,
            angle_thresh_deg=cur_thresh,
            nms_radius=cur_nms,
            max_keep=max_cur
        ).tolist())
    else:
        idx_cur = set()

    idx_all = sorted(idx_rdp.union(idx_cur))

    if len(idx_all) < min_points:
        step = max(1, N // min_points)
        idx_all = list(range(0, N, step))[:min_points]
    return contour_xy[idx_all]


def contour_area_signed(contour_xy):
    pts = contour_xy.astype(np.float64)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))


def reorder_paths_greedy(paths):
    if not paths:
        return []

    used = [False] * len(paths)
    order = []
    starts = [p['points'][0] for p in paths]
    start_stack = np.vstack(starts)
    curr_idx = int(np.argmin(start_stack[:, 0] + start_stack[:, 1]))

    used[curr_idx] = True
    order.append(curr_idx)
    curr_pos = paths[curr_idx]['points'][-1]

    for _ in range(len(paths) - 1):
        best = None
        best_cost = 1e18
        best_reverse = False

        for i, p in enumerate(paths):
            if used[i]:
                continue
            pts = p['points']
            d_fwd = np.linalg.norm(pts[0] - curr_pos)
            d_rev = np.linalg.norm(pts[-1] - curr_pos)
            if d_fwd < best_cost:
                best_cost, best, best_reverse = d_fwd, i, False
            if d_rev < best_cost:
                best_cost, best, best_reverse = d_rev, i, True

        if best is None:
            break

        used[best] = True
        if best_reverse:
            paths[best]['points'] = paths[best]['points'][::-1]
        order.append(best)
        curr_pos = paths[best]['points'][-1]

    return [paths[i] for i in order]

def maybe_reorder_paths(paths, use_path_reordering=True):
    if not use_path_reordering:
        return paths
    return reorder_paths_greedy(paths)

def densify_polyline(pts, step_px=0, closed=True):
    if step_px is None or step_px <= 0 or len(pts) < 2:
        return pts.copy()

    P = []
    M = len(pts)
    segments = M if closed and M > 2 else M - 1

    for i in range(segments):
        a = pts[i]
        b = pts[(i + 1) % M]
        P.append(a)
        seg = b - a
        L = float(np.hypot(seg[0], seg[1]))
        if L <= 1e-6:
            continue
        n = int(L // step_px)
        for k in range(1, n):
            t = k / n
            P.append(np.round((1 - t) * a + t * b).astype(np.int32))

    if not closed:
        P.append(pts[-1])

    return np.vstack(P).astype(np.int32)


def eps_from_contour(pts, base=0.002, min_px=0.6, max_px=1.6):
    per = cv2.arcLength(pts.reshape(-1, 1, 2), True)
    return float(np.clip(base * per, min_px, max_px))


# =========================== 预览显示 ===========================
def show_image(title, img, wait=0):
    cv2.imshow(title, img)
    cv2.waitKey(wait)


# =========================== 渲染与导出 ===========================
def render_keypoints_image(
    paths,
    out_size=(1600, 1200),
    padding=80,
    point_radius=2,
    point_color=(0, 0, 0),
    bg_color=(255, 255, 255),
    connect=False,
    close_loop=True,
    resample_step_px=4,
    antialias=True,
    save_path="keypoints_render.png",
    show_window=True
):
    all_pts = [p['points'] for p in paths]
    if not all_pts:
        raise ValueError("paths 为空")

    concat = np.vstack(all_pts).astype(np.float32)
    min_xy = np.min(concat, axis=0)
    max_xy = np.max(concat, axis=0)
    wh = max_xy - min_xy
    wh[wh == 0] = 1

    if out_size is None:
        W = int(wh[0] + 2 * padding)
        H = int(wh[1] + 2 * padding)
    else:
        W, H = map(int, out_size)

    scale = max(min((W - 2 * padding) / wh[0], (H - 2 * padding) / wh[1]), 1e-6)

    aa = 2 if antialias else 1
    W2, H2 = W * aa, H * aa
    pad2 = padding * aa
    scale2 = scale * aa
    radius2 = max(1, int(round(point_radius * aa)))
    canvas = np.full((H2, W2, 3), bg_color, dtype=np.uint8)

    for p in paths:
        pts_t = np.round((p['points'].astype(np.float32) - min_xy) * scale2 + pad2).astype(np.int32)
        path_closed = p.get('closed', close_loop)
        pts_draw = densify_polyline(pts_t, step_px=int(resample_step_px * aa), closed=path_closed)

        for x, y in pts_draw:
            cv2.circle(canvas, (int(x), int(y)), radius2, point_color, -1, lineType=cv2.LINE_AA)

        if connect and len(pts_t) >= 2:
            pts_poly = np.vstack([pts_t, pts_t[0]]) if path_closed and len(pts_t) > 2 else pts_t
            for i in range(len(pts_poly) - 1):
                cv2.line(canvas, tuple(pts_poly[i]), tuple(pts_poly[i + 1]), (200, 200, 200), 1, lineType=cv2.LINE_AA)

    if aa > 1:
        canvas = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA)

    cv2.imwrite(save_path, canvas)
    print(f"[OK] 关键点渲染图: {os.path.abspath(save_path)} ({W}x{H})")

    if show_window:
        show_image("Keypoints Render", canvas)

    return canvas


def choose_origin_top_left(poly_points):
    concat = np.vstack(poly_points).astype(np.float32)
    idx = np.argmin(concat[:, 0] + concat[:, 1])
    return int(concat[idx, 0]), int(concat[idx, 1])


def ensure_int_points(pts):
    pts = np.asarray(pts)
    return pts if pts.dtype.kind == 'i' else np.round(pts).astype(np.int32)


def export_points_list(poly_points, origin, out_csv, out_xlsx=None):
    ox, oy = origin
    rows = []
    for pid, pts in enumerate(poly_points):
        pts = ensure_int_points(pts)
        for j, (x, y) in enumerate(pts):
            rows.append([pid, j, int(x), int(y), int(x) - ox, int(y) - oy])

    np.savetxt(
        out_csv,
        np.array(rows, dtype=np.int32),
        delimiter=",",
        fmt="%d",
        header="path_id,point_idx,x,y,rel_x,rel_y",
        comments=''
    )
    print(f"[OK] 点清单 CSV: {os.path.abspath(out_csv)}")

    if out_xlsx:
        try:
            import pandas as pd
            pd.DataFrame(rows, columns=["path_id", "point_idx", "x", "y", "rel_x", "rel_y"]).to_excel(out_xlsx, index=False)
            print(f"[OK] 点清单 XLSX: {os.path.abspath(out_xlsx)}")
        except Exception as e:
            print(f"[WARN] 写 XLSX 失败，已保留 CSV。原因: {e}")


def export_paths_with_pen(poly_points, origin, out_csv, close_loop=True, closed_flags=None):
    ox, oy = origin
    rows = []

    if closed_flags is None:
        closed_flags = [close_loop] * len(poly_points)

    for pid, pts in enumerate(poly_points):
        pts = ensure_int_points(pts)
        is_closed = closed_flags[pid] if pid < len(closed_flags) else close_loop
        pts_exp = np.vstack([pts, pts[0]]) if is_closed and len(pts) > 2 else pts

        x0, y0 = int(pts_exp[0, 0]), int(pts_exp[0, 1])
        rows.append([pid, -1, x0, y0, 0, x0 - ox, y0 - oy])

        for j, (x, y) in enumerate(pts_exp):
            rows.append([pid, j, int(x), int(y), 1, int(x) - ox, int(y) - oy])

    np.savetxt(
        out_csv,
        np.array(rows, dtype=np.int32),
        delimiter=",",
        fmt="%d",
        header="path_id,point_idx,x,y,pen,rel_x,rel_y",
        comments=''
    )
    print(f"[OK] 绘图序列 CSV: {os.path.abspath(out_csv)}")


def export_points_grid(poly_points, origin, grid_step_px, out_csv, y_up=True, count_mode=False):
    ox, oy = origin
    occ = {}
    gx_min = gy_min = +10 ** 9
    gx_max = gy_max = -10 ** 9

    for pts in poly_points:
        pts = ensure_int_points(pts)
        for x, y in pts:
            xr, yr = x - ox, y - oy
            if y_up:
                yr = -yr
            gx = int(np.floor(xr / float(grid_step_px)))
            gy = int(np.floor(yr / float(grid_step_px)))
            occ[(gy, gx)] = occ.get((gy, gx), 0) + 1
            gx_min, gx_max = min(gx_min, gx), max(gx_max, gx)
            gy_min, gy_max = min(gy_min, gy), max(gy_max, gy)

    if not occ:
        print("[WARN] 没有点可写入网格表。")
        return

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["y\\x"] + [str(gx) for gx in range(gx_min, gx_max + 1)])
        for gy in range(gy_max, gy_min - 1, -1):
            row = [str(gy)]
            for gx in range(gx_min, gx_max + 1):
                v = occ.get((gy, gx), 0)
                row.append(str(v if count_mode else (1 if v > 0 else 0)))
            w.writerow(row)

    print(
        f"[OK] 坐标系表格 CSV: {os.path.abspath(out_csv)} "
        f"(step={grid_step_px}px, x:[{gx_min},{gx_max}], y:[{gy_min},{gy_max}], "
        f"{'计数' if count_mode else '占用'}, y轴{'上正' if y_up else '下正'})"
    )


def export_all_coordinates(paths, base_name="coords", close_loop=True, grid_step_px=5):
    poly_points = [np.asarray(p['points']) for p in paths]
    closed_flags = [bool(p.get('closed', close_loop)) for p in paths]
    origin = choose_origin_top_left(poly_points)
    print(f"[INFO] 全局原点(top_left): ({origin[0]}, {origin[1]})")

    export_points_list(poly_points, origin, f"{base_name}_points_list.csv", f"{base_name}_points_list.xlsx")
    export_paths_with_pen(poly_points, origin, f"{base_name}_paths_with_pen.csv", close_loop=close_loop, closed_flags=closed_flags)
    export_points_grid(poly_points, origin, grid_step_px=grid_step_px, out_csv=f"{base_name}_points_grid.csv", y_up=True, count_mode=False)
    return origin


def read_paths_from_csv(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        first = next(r, None)
        if first is None:
            raise ValueError("CSV 为空")

        def is_number(s):
            try:
                float(s)
                return True
            except Exception:
                return False

        header = None if all(is_number(x) for x in first) else [h.strip().lower() for h in first]
        if header is None:
            rows.append(first)
        for row in r:
            if row:
                rows.append(row)

    if header:
        name_to_idx = {n: i for i, n in enumerate(header)}
        pid_i = name_to_idx.get("path_id", 0)
        pidx_i = name_to_idx.get("point_idx", 1)
        x_i = name_to_idx.get("x", 2)
        y_i = name_to_idx.get("y", 3)
        pen_i = name_to_idx.get("pen", 4)
        rx_i = name_to_idx.get("rel_x", None)
        ry_i = name_to_idx.get("rel_y", None)
    else:
        pid_i, pidx_i, x_i, y_i, pen_i, rx_i, ry_i = 0, 1, 2, 3, 4, 5, 6

    parsed = []
    for r in rows:
        if len(r) <= max(pen_i, x_i, y_i, pid_i, pidx_i):
            continue
        pid = int(float(r[pid_i]))
        pidx = int(float(r[pidx_i]))
        x = float(r[x_i])
        y = float(r[y_i])
        pen = int(float(r[pen_i]))
        rx = float(r[rx_i]) if (rx_i is not None and rx_i < len(r)) else None
        ry = float(r[ry_i]) if (ry_i is not None and ry_i < len(r)) else None
        parsed.append((pid, pidx, x, y, pen, rx, ry))

    if not parsed:
        raise ValueError("CSV 行解析为空，请检查文件内容或列顺序。")

    if any(p[5] is None or p[6] is None for p in parsed):
        minx = min(p[2] for p in parsed)
        miny = min(p[3] for p in parsed)
        parsed = [(pid, pidx, x, y, pen, x - minx, y - miny) for pid, pidx, x, y, pen, rx, ry in parsed]

    paths = defaultdict(list)
    for pid, pidx, x, y, pen, rx, ry in parsed:
        paths[pid].append((pidx, pen, x, y, rx, ry))
    for pid in paths:
        paths[pid].sort(key=lambda t: t[0])
    return paths


# =========================== SVG ===========================
def _strip_ns(tag):
    return tag.split('}')[-1] if '}' in tag else tag


def _parse_float(v, default=0.0):
    if v is None:
        return default
    v = str(v).strip()
    for unit, scale in [('px', 1.0), ('mm', 1.0), ('cm', 10.0)]:
        if v.endswith(unit):
            return float(v[:-len(unit)]) * scale
    return float(v)


def _sample_svg_segment(seg, n_samples):
    pts = []
    for i in range(n_samples):
        p = seg.point(i / max(n_samples - 1, 1))
        pts.append([p.real, p.imag])
    return np.asarray(pts, dtype=np.float32)


def _sample_svg_path_d_multi(d, sample_step=2.0, min_samples=8, split_tol=1e-6):
    path = parse_path(d)
    if len(path) == 0:
        return []

    polylines, curr_pts, prev_end = [], [], None
    for seg in path:
        seg_len = max(float(seg.length(error=1e-4)), 1e-9)
        n = max(min_samples, int(math.ceil(seg_len / max(sample_step, 1e-6))) + 1)
        seg_pts = _sample_svg_segment(seg, n)
        seg_start = np.array([seg.start.real, seg.start.imag], dtype=np.float32)
        seg_end = np.array([seg.end.real, seg.end.imag], dtype=np.float32)

        if prev_end is not None and np.linalg.norm(seg_start - prev_end) > split_tol:
            if curr_pts:
                polylines.append(np.asarray(curr_pts, dtype=np.float32))
            curr_pts = []

        if not curr_pts:
            curr_pts.extend(seg_pts.tolist())
        elif np.linalg.norm(np.asarray(curr_pts[-1]) - seg_pts[0]) <= split_tol:
            curr_pts.extend(seg_pts[1:].tolist())
        else:
            curr_pts.extend(seg_pts.tolist())

        prev_end = seg_end

    if curr_pts:
        polylines.append(np.asarray(curr_pts, dtype=np.float32))

    out = []
    for pts in polylines:
        if len(pts) == 0:
            continue
        keep = [0]
        for i in range(1, len(pts)):
            if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-6:
                keep.append(i)
        pts = pts[keep]
        if len(pts) > 0:
            out.append(pts)
    return out


def _parse_points_attr(points_str):
    if not points_str:
        return np.zeros((0, 2), dtype=np.float32)
    vals = [float(x) for x in points_str.replace(',', ' ').split()]
    if len(vals) < 2:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray([[vals[i], vals[i + 1]] for i in range(0, len(vals) - 1, 2)], dtype=np.float32)


def _sample_circle(cx, cy, r, sample_step=2.0, min_samples=36):
    if r <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    n = max(min_samples, int(math.ceil((2 * math.pi * r) / max(sample_step, 1e-6))))
    return np.asarray(
        [[cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)] for i in range(n)],
        dtype=np.float32
    )


def _sample_ellipse(cx, cy, rx, ry, sample_step=2.0, min_samples=36):
    if rx <= 0 or ry <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    per = math.pi * (3 * (rx + ry) - math.sqrt((3 * rx + ry) * (rx + 3 * ry)))
    n = max(min_samples, int(math.ceil(per / max(sample_step, 1e-6))))
    return np.asarray(
        [[cx + rx * math.cos(2 * math.pi * i / n), cy + ry * math.sin(2 * math.pi * i / n)] for i in range(n)],
        dtype=np.float32
    )


def _sample_rect(x, y, w, h):
    if w <= 0 or h <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)


def _sample_line(x1, y1, x2, y2, sample_step=2.0):
    a = np.array([x1, y1], dtype=np.float32)
    b = np.array([x2, y2], dtype=np.float32)
    L = float(np.linalg.norm(b - a))
    if L < 1e-9:
        return a.reshape(1, 2)
    n = max(2, int(math.ceil(L / max(sample_step, 1e-6))) + 1)
    return np.asarray([(1 - i / (n - 1)) * a + (i / (n - 1)) * b for i in range(n)], dtype=np.float32)


def _is_closed_points(pts, tol=1e-3):
    return pts is not None and len(pts) >= 3 and np.linalg.norm(pts[0] - pts[-1]) <= tol


def _close_if_needed(pts, closed):
    if pts is None or len(pts) == 0:
        return pts
    return np.vstack([pts, pts[0]]) if closed and not _is_closed_points(pts) else pts


def _remove_duplicate_tail(pts, tol=1e-6):
    if pts is None or len(pts) < 2:
        return pts
    return pts[:-1] if np.linalg.norm(pts[0] - pts[-1]) <= tol else pts


def _resample_polyline_uniform(pts, step=2.0, closed=False):
    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) < 2 or step <= 0:
        return pts

    pts2 = np.vstack([pts, pts[0]]) if closed and np.linalg.norm(pts[0] - pts[-1]) > 1e-6 else pts.copy()
    seg_lens = np.linalg.norm(pts2[1:] - pts2[:-1], axis=1)
    total = float(np.sum(seg_lens))
    if total < 1e-9:
        return pts[:1].copy()

    n = max(2, int(math.ceil(total / step)) + 1)
    d_targets = np.linspace(0, total, n)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    out, j = [], 0

    for d in d_targets:
        while j < len(seg_lens) - 1 and cum[j + 1] < d:
            j += 1
        l0, l1 = cum[j], cum[j + 1]
        a, b = pts2[j], pts2[j + 1]
        if l1 - l0 < 1e-9:
            p = a
        else:
            t = (d - l0) / (l1 - l0)
            p = (1 - t) * a + t * b
        out.append(p)

    out = np.asarray(out, dtype=np.float32)
    return _remove_duplicate_tail(out) if closed else out


def load_svg_as_paths(svg_path, sample_step=2.0, simplify=False, simplify_epsilon=1.0,
                      auto_close=True, min_points=2, flip_y=False):
    if not os.path.exists(svg_path):
        raise FileNotFoundError(f"SVG 文件不存在: {svg_path}")

    root = etree.parse(svg_path).getroot()
    out_paths = []

    for elem in root.iter():
        tag = _strip_ns(elem.tag)
        pts, closed = None, False

        if tag == 'path':
            d = elem.get('d')
            if d:
                for sub_pts in _sample_svg_path_d_multi(d, sample_step=sample_step):
                    if len(sub_pts) < min_points:
                        continue
                    sub_closed = _is_closed_points(sub_pts) or ('Z' in d or 'z' in d)
                    if auto_close and sub_closed:
                        sub_pts = _close_if_needed(sub_pts, True)
                        sub_pts = _remove_duplicate_tail(sub_pts)
                    sub_pts = _resample_polyline_uniform(sub_pts, step=sample_step, closed=sub_closed)
                    if flip_y:
                        sub_pts[:, 1] = -sub_pts[:, 1]
                    if simplify and len(sub_pts) >= 3:
                        sub_pts = cv2.approxPolyDP(
                            sub_pts.reshape(-1, 1, 2).astype(np.float32),
                            epsilon=float(simplify_epsilon),
                            closed=sub_closed
                        )[:, 0, :]
                    sub_pts = np.round(sub_pts).astype(np.int32)
                    if len(sub_pts) >= min_points:
                        out_paths.append({'points': sub_pts, 'parent': -1, 'closed': sub_closed})
                continue

        elif tag == 'polygon':
            pts, closed = _parse_points_attr(elem.get('points')), True
        elif tag == 'polyline':
            pts, closed = _parse_points_attr(elem.get('points')), False
        elif tag == 'rect':
            pts, closed = _sample_rect(
                _parse_float(elem.get('x', 0)),
                _parse_float(elem.get('y', 0)),
                _parse_float(elem.get('width', 0)),
                _parse_float(elem.get('height', 0))
            ), True
        elif tag == 'circle':
            pts, closed = _sample_circle(
                _parse_float(elem.get('cx', 0)),
                _parse_float(elem.get('cy', 0)),
                _parse_float(elem.get('r', 0)),
                sample_step=sample_step
            ), True
        elif tag == 'ellipse':
            pts, closed = _sample_ellipse(
                _parse_float(elem.get('cx', 0)),
                _parse_float(elem.get('cy', 0)),
                _parse_float(elem.get('rx', 0)),
                _parse_float(elem.get('ry', 0)),
                sample_step=sample_step
            ), True
        elif tag == 'line':
            pts, closed = _sample_line(
                _parse_float(elem.get('x1', 0)),
                _parse_float(elem.get('y1', 0)),
                _parse_float(elem.get('x2', 0)),
                _parse_float(elem.get('y2', 0)),
                sample_step=sample_step
            ), False

        if pts is None or len(pts) < min_points:
            continue

        if auto_close and closed:
            pts = _close_if_needed(pts, True)
            pts = _remove_duplicate_tail(pts)
        pts = _resample_polyline_uniform(pts, step=sample_step, closed=closed)

        if flip_y:
            pts[:, 1] = -pts[:, 1]

        if simplify and len(pts) >= 3:
            pts = cv2.approxPolyDP(
                pts.reshape(-1, 1, 2).astype(np.float32),
                epsilon=float(simplify_epsilon),
                closed=closed
            )[:, 0, :]

        pts = np.round(pts).astype(np.int32)
        if len(pts) >= min_points:
            out_paths.append({'points': pts, 'parent': -1, 'closed': closed})

    if not out_paths:
        raise ValueError(f"SVG 中未提取到有效路径: {svg_path}")
    return out_paths


# =========================== DXF ===========================
def _sample_arc(cx, cy, r, start_deg, end_deg, sample_step=2.0, min_samples=12):
    if r <= 0:
        return np.zeros((0, 2), dtype=np.float32)

    start_deg = float(start_deg)
    end_deg = float(end_deg)
    if end_deg < start_deg:
        end_deg += 360.0

    sweep_deg = end_deg - start_deg
    arc_len = abs(math.radians(sweep_deg) * r)
    n = max(min_samples, int(math.ceil(arc_len / max(sample_step, 1e-6))) + 1)

    return np.asarray([
        [
            cx + r * math.cos(math.radians(start_deg + sweep_deg * i / max(n - 1, 1))),
            cy + r * math.sin(math.radians(start_deg + sweep_deg * i / max(n - 1, 1)))
        ]
        for i in range(n)
    ], dtype=np.float32)


def _sample_dxf_line(entity, sample_step=2.0):
    s, e = entity.dxf.start, entity.dxf.end
    return _sample_line(float(s[0]), float(s[1]), float(e[0]), float(e[1]), sample_step=sample_step)


def _sample_dxf_circle(entity, sample_step=2.0, min_samples=36):
    c, r = entity.dxf.center, float(entity.dxf.radius)
    return _sample_circle(float(c[0]), float(c[1]), r, sample_step=sample_step, min_samples=min_samples)


def _sample_dxf_arc(entity, sample_step=2.0, min_samples=12):
    c, r = entity.dxf.center, float(entity.dxf.radius)
    return _sample_arc(
        float(c[0]), float(c[1]), r,
        float(entity.dxf.start_angle), float(entity.dxf.end_angle),
        sample_step=sample_step, min_samples=min_samples
    )


def _sample_dxf_lwpolyline(entity, sample_step=2.0):
    try:
        pts_raw = list(entity.get_points("xy"))
    except Exception:
        pts_raw = []

    if not pts_raw:
        return np.zeros((0, 2), dtype=np.float32), False

    closed = bool(entity.closed)
    pts = np.asarray([[float(x), float(y)] for x, y in pts_raw], dtype=np.float32)
    pts = _resample_polyline_uniform(pts, step=sample_step, closed=closed)
    if closed:
        pts = _close_if_needed(pts, True)
        pts = _remove_duplicate_tail(pts)
    return pts, closed


def _sample_dxf_polyline(entity, sample_step=2.0):
    try:
        pts = [[float(v.dxf.location[0]), float(v.dxf.location[1])] for v in entity.vertices]
    except Exception:
        pts = []

    if not pts:
        return np.zeros((0, 2), dtype=np.float32), False

    pts = np.asarray(pts, dtype=np.float32)
    try:
        closed = bool(entity.is_closed)
    except Exception:
        try:
            closed = bool(entity.closed)
        except Exception:
            closed = False

    pts = _resample_polyline_uniform(pts, step=sample_step, closed=closed)
    if closed:
        pts = _close_if_needed(pts, True)
        pts = _remove_duplicate_tail(pts)
    return pts, closed


def _sample_dxf_ellipse(entity, sample_step=2.0, min_samples=24):
    center = np.array(entity.dxf.center[:2], dtype=np.float32)
    major = np.array(entity.dxf.major_axis[:2], dtype=np.float32)
    ratio = float(entity.dxf.ratio)
    start_param = float(entity.dxf.start_param)
    end_param = float(entity.dxf.end_param)

    major_len = float(np.linalg.norm(major))
    if major_len < 1e-9 or ratio <= 0:
        return np.zeros((0, 2), dtype=np.float32), False

    major_unit = major / major_len
    minor = np.array([-major_unit[1], major_unit[0]], dtype=np.float32) * major_len * ratio
    closed = abs(abs(end_param - start_param) - 2 * math.pi) < 1e-4

    a, b = major_len, major_len * ratio
    perimeter = math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))
    total_len = perimeter if closed else perimeter * abs(end_param - start_param) / (2 * math.pi)
    n = max(min_samples, int(math.ceil(total_len / max(sample_step, 1e-6))) + 1)

    pts = np.asarray([
        center
        + major * math.cos(start_param + (end_param - start_param) * i / max(n - 1, 1))
        + minor * math.sin(start_param + (end_param - start_param) * i / max(n - 1, 1))
        for i in range(n)
    ], dtype=np.float32)

    if closed:
        pts = _close_if_needed(pts, True)
        pts = _remove_duplicate_tail(pts)
    return pts, closed


def _sample_dxf_spline(entity, sample_step=2.0):
    pts = []
    try:
        for p in entity.flattening(distance=max(sample_step * 0.5, 0.1)):
            pts.append([float(p[0]), float(p[1])])
    except Exception:
        try:
            pts = [[float(p[0]), float(p[1])] for p in entity.control_points]
        except Exception:
            pts = []

    if len(pts) < 2:
        return np.zeros((0, 2), dtype=np.float32), False

    pts = np.asarray(pts, dtype=np.float32)
    try:
        closed = bool(entity.closed)
    except Exception:
        closed = _is_closed_points(pts)

    pts = _resample_polyline_uniform(pts, step=sample_step, closed=closed)
    if closed:
        pts = _close_if_needed(pts, True)
        pts = _remove_duplicate_tail(pts)
    return pts, closed


def load_dxf_as_paths(dxf_path, sample_step=2.0, simplify=True, simplify_epsilon=1.0,
                      auto_close=True, min_points=2, flip_y=False, layers=None,
                      allowed_types=None, explode_insert=True):
    if not os.path.exists(dxf_path):
        raise FileNotFoundError(f"DXF 文件不存在: {dxf_path}")

    msp = ezdxf.readfile(dxf_path).modelspace()
    print("[DEBUG] DXF layers in modelspace:")
    for e in msp:
        try:
            print(e.dxftype(), e.dxf.layer, getattr(e.dxf, "linetype", ""))
        except Exception:
            pass
    if layers is not None:
        layers = set(layers)
    if allowed_types is not None:
        allowed_types = set(str(x).upper() for x in allowed_types)

    out_paths = []
    entities = list(msp)
    idx = 0

    while idx < len(entities):
        entity = entities[idx]
        idx += 1
        etype = entity.dxftype().upper()

        if allowed_types is not None and etype not in allowed_types:
            continue

        if layers is not None:
            try:
                if entity.dxf.layer not in layers:
                    continue
            except Exception:
                continue

        try:
            pts, closed = None, False

            if etype == 'LINE':
                pts = _sample_dxf_line(entity, sample_step=sample_step)
            elif etype == 'LWPOLYLINE':
                pts, closed = _sample_dxf_lwpolyline(entity, sample_step=sample_step)
            elif etype == 'POLYLINE':
                pts, closed = _sample_dxf_polyline(entity, sample_step=sample_step)
            elif etype == 'CIRCLE':
                pts, closed = _sample_dxf_circle(entity, sample_step=sample_step), True
            elif etype == 'ARC':
                pts = _sample_dxf_arc(entity, sample_step=sample_step)
            elif etype == 'ELLIPSE':
                pts, closed = _sample_dxf_ellipse(entity, sample_step=sample_step)
            elif etype == 'SPLINE':
                pts, closed = _sample_dxf_spline(entity, sample_step=sample_step)
            elif etype == 'INSERT' and explode_insert:
                try:
                    entities.extend(list(entity.virtual_entities()))
                except Exception as e:
                    print(f"[WARN] INSERT 展开失败: {e}")
                continue
            else:
                continue

            if pts is None or len(pts) < min_points:
                continue

            pts = np.asarray(pts, dtype=np.float32)

            if auto_close and closed:
                pts = _close_if_needed(pts, True)
                pts = _remove_duplicate_tail(pts)
            pts = _resample_polyline_uniform(pts, step=sample_step, closed=closed)

            if flip_y:
                pts[:, 1] = -pts[:, 1]

            if simplify and len(pts) >= 3:
                pts = cv2.approxPolyDP(
                    pts.reshape(-1, 1, 2).astype(np.float32),
                    epsilon=float(simplify_epsilon),
                    closed=closed
                )[:, 0, :]

            pts = np.round(pts).astype(np.int32)
            if len(pts) < min_points:
                continue

            out_paths.append({'points': pts, 'parent': -1, 'closed': bool(closed)})

        except Exception as e:
            print(f"[WARN] 处理 DXF 实体 {etype} 失败: {e}")

    if not out_paths:
        raise ValueError(f"DXF 中未提取到有效路径: {dxf_path}")

    for p in out_paths:
        pts = p['points']
        if len(pts) >= 3 and p.get('closed', False) and contour_area_signed(pts) < 0:
            p['points'] = pts[::-1]

    return out_paths


# =========================== 统一输入 ===========================
def load_input_as_paths(
        input_path,
        input_type="auto",
        svg_sample_step=2.0,
        svg_simplify=True,
        svg_simplify_epsilon=1.0,
        dxf_sample_step=0.5,
        dxf_simplify=False,
        dxf_simplify_epsilon=0.1,
        dxf_flip_y=False,
        dxf_layers=None,
        dxf_allowed_types=None,
        dxf_explode_insert=True,
        retr_mode='CCOMP',
        min_outer_area=150.0,
        min_hole_area=6.0,
        min_arc_len=30.0,
        use_otsu=True,
        use_adaptive=False,
        adaptive_block=31,
        adaptive_C=5,
        min_component_area=200,
        open_kernel=3,
        close_kernel=1,
        max_cur_corners=None,
        use_curvature_corners=True,
        use_path_reordering=True,
):
    ext = os.path.splitext(input_path)[1].lower()
    if input_type == "auto":
        input_type = "svg" if ext == ".svg" else "dxf" if ext == ".dxf" else "image"

    if input_type == "svg":
        paths = load_svg_as_paths(
            input_path,
            sample_step=svg_sample_step,
            simplify=svg_simplify,
            simplify_epsilon=svg_simplify_epsilon,
            auto_close=True,
            min_points=2,
            flip_y=False
        )
        return maybe_reorder_paths(paths, use_path_reordering=use_path_reordering)

    if input_type == "dxf":
        paths = load_dxf_as_paths(
            input_path,
            sample_step=dxf_sample_step,
            simplify=dxf_simplify,
            simplify_epsilon=dxf_simplify_epsilon,
            auto_close=True,
            min_points=2,
            flip_y=dxf_flip_y,
            layers=dxf_layers,
            allowed_types=dxf_allowed_types,
            explode_insert=dxf_explode_insert
        )
        return maybe_reorder_paths(paths, use_path_reordering=use_path_reordering)

    # ===== 图片流程：恢复中间过程显示 =====
    img = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图像: {input_path}")

    show_image("1 - Original", img)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    show_image("2 - Gray", gray)

    binary = auto_threshold(gray, use_otsu=use_otsu, adaptive=use_adaptive, block_size=adaptive_block, C=adaptive_C)
    show_image("3 - Threshold", binary)

    binary = morph_cleanup(binary, open_ks=open_kernel, close_ks=close_kernel)
    show_image("4 - Morph Cleanup", binary)

    binary = remove_small_components(binary, min_area=min_component_area)
    show_image("5 - Remove Small Components", binary)

    binary = enhance_thin_strokes(gray, binary, canny_lo=60, canny_hi=160, edge_dilate=1)
    show_image("6 - Enhance Thin Strokes", binary)

    retr_map = {
        'EXTERNAL': cv2.RETR_EXTERNAL,
        'CCOMP': cv2.RETR_CCOMP,
        'TREE': cv2.RETR_TREE
    }
    contours, H = cv2.findContours(binary, retr_map.get(retr_mode.upper(), cv2.RETR_CCOMP), cv2.CHAIN_APPROX_NONE)
    H = normalize_hierarchy(H)

    if len(contours) == 0:
        raise ValueError("未找到任何轮廓。")

    contour_vis = img.copy()
    cv2.drawContours(contour_vis, contours, -1, (0, 0, 255), 1)
    show_image("7 - All Contours", contour_vis)

    kept, parents = [], []
    for i, c in enumerate(contours):
        pidx = parent_at(H, i)
        area = float(cv2.contourArea(c))
        arc = float(cv2.arcLength(c, True))
        area_thr = min_outer_area if pidx == -1 else min_hole_area
        if area >= area_thr or arc >= min_arc_len:
            kept.append(c[:, 0, :])
            parents.append(pidx)

    if not kept:
        raise ValueError("轮廓均被面积/周长阈值过滤，请调低参数。")

    kept_vis = np.full_like(img, 255)
    for c in kept:
        cv2.polylines(kept_vis, [c.astype(np.int32)], True, (0, 0, 255), 1)
    show_image("8 - Filtered Contours", kept_vis)

    paths = []
    simp_vis = np.full_like(img, 255)

    for i, pts in enumerate(kept):
        simp = unify_with_rdp_and_curvature(
            pts,
            epsilon_px=eps_from_contour(pts),
            cur_window=2,
            cur_thresh=14.0,
            cur_nms=2,
            max_cur=max_cur_corners,
            min_points=3,
            use_curvature = use_curvature_corners
        )

        sa = contour_area_signed(simp)
        if (parents[i] == -1 and sa < 0) or (parents[i] != -1 and sa > 0):
            simp = simp[::-1]  # 外轮廓统一CCW，孔洞统一CW

        paths.append({'points': simp.astype(np.int32), 'parent': parents[i], 'closed': True})

        simp_i = simp.astype(np.int32)
        cv2.polylines(simp_vis, [simp_i], True, (0, 0, 255), 1)
        for x, y in simp_i:
            cv2.circle(simp_vis, (int(x), int(y)), 2, (255, 0, 0), -1)

    show_image("9 - Simplified Keypoints", simp_vis)

    return maybe_reorder_paths(paths, use_path_reordering=use_path_reordering)


# =========================== RAPID辅助 ===========================
def turn_angle_deg(a, b, c):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    v1, v2 = b - a, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    return float(abs(math.degrees(math.atan2(cross, dot))))


def segment_length_mm(p1, p2):
    return float(np.linalg.norm(np.asarray(p2, dtype=float) - np.asarray(p1, dtype=float)))


def split_long_segments(points_xy, max_segment_len_mm=2.0):
    if points_xy is None or len(points_xy) < 2 or max_segment_len_mm is None or max_segment_len_mm <= 0:
        return points_xy

    out = [np.asarray(points_xy[0], dtype=float)]
    for i in range(1, len(points_xy)):
        a = np.asarray(out[-1], dtype=float)
        b = np.asarray(points_xy[i], dtype=float)
        seg = b - a
        L = float(np.linalg.norm(seg))
        if L <= max_segment_len_mm:
            out.append(b)
            continue
        n = int(math.ceil(L / max_segment_len_mm))
        for k in range(1, n + 1):
            out.append(a + (k / n) * seg)
    return out


def choose_speed_and_zone(seg_len_mm, turn_deg, fast_v="vWeldFast", mid_v="vWeldMid", slow_v="vWeldSlow"):
    if turn_deg >= 60.0 or seg_len_mm <= 1.5:
        return slow_v, "fine"
    if turn_deg >= 25.0 or seg_len_mm <= 4.0:
        return mid_v, "z1"
    return fast_v, "z5"


# =========================== RAPID导出 ===========================
def generate_rapid_from_csv(
    csv_path=r"D:\py\pydevelopment\uow_coords_paths_with_pen.csv",
    out_mod="DrawFromCSV.mod",
    mm_per_px=1.0,
    y_up=True,
    z_draw=0.0,
    z_clear=10.0,
    tool_name="MyTool",
    wobj_name="wobj0",
    module_name="DrawFromCSV",
    max_segment_len_mm=2.0,
    weld_speed_fast=80.0,
    weld_speed_mid=45.0,
    weld_speed_slow=20.0,
    travel_speed=150.0
):
    paths = read_paths_from_csv(csv_path)
    if not paths:
        raise ValueError(f"CSV 中未读取到任何路径: {csv_path}")

    lines = [
        f"MODULE {module_name}",
        f"  CONST speeddata vWeldFast:=[{weld_speed_fast:.1f},500,5000,1000];",
        f"  CONST speeddata vWeldMid:=[{weld_speed_mid:.1f},500,5000,1000];",
        f"  CONST speeddata vWeldSlow:=[{weld_speed_slow:.1f},500,5000,1000];",
        f"  CONST speeddata vTravel:=[{travel_speed:.1f},500,5000,1000];",
        "  VAR robtarget pRef:=[[1250,250,500],[0,0,1,0],[0,0,1,0],[9E9,9E9,9E9,9E9,9E9,9E9]];",
        "",
        "  PROC DrawPicture()"
    ]

    for pid in sorted(paths.keys()):
        pts = paths[pid]
        if not pts:
            continue

        draw_pts = []
        start_pt = None

        for pidx, pen, x, y, rx, ry in pts:
            X = float(rx) * float(mm_per_px)
            Y = float(-ry if y_up else ry) * float(mm_per_px)
            if pidx == -1 and pen == 0:
                start_pt = np.array([X, Y], dtype=float)
            if pen == 1:
                draw_pts.append(np.array([X, Y], dtype=float))

        if not draw_pts:
            continue
        if start_pt is None:
            start_pt = draw_pts[0].copy()

        draw_pts = split_long_segments(draw_pts, max_segment_len_mm=max_segment_len_mm)
        lines.append(f"    ! Path {pid}")
        lines.append(
            f"    MoveJ Offs(pRef,{start_pt[0]:.3f},{start_pt[1]:.3f},{z_clear:.3f}), "
            f"vTravel, fine, {tool_name}\\WObj:={wobj_name};"
        )
        lines.append(
            f"    MoveL Offs(pRef,{start_pt[0]:.3f},{start_pt[1]:.3f},{z_draw:.3f}), "
            f"vWeldSlow, fine, {tool_name}\\WObj:={wobj_name};"
        )

        for i, curr in enumerate(draw_pts):
            prev = start_pt if i == 0 else draw_pts[i - 1]
            nxt = draw_pts[i + 1] if i < len(draw_pts) - 1 else None
            angle = turn_angle_deg(prev, curr, nxt) if nxt is not None else 0.0
            seg_len = segment_length_mm(prev, curr)
            speed_name, zone_name = choose_speed_and_zone(seg_len, angle)
            lines.append(
                f"    MoveL Offs(pRef,{curr[0]:.3f},{curr[1]:.3f},{z_draw:.3f}), "
                f"{speed_name}, {zone_name}, {tool_name}\\WObj:={wobj_name};"
            )

        end_pt = draw_pts[-1]
        lines.append(
            f"    MoveL Offs(pRef,{end_pt[0]:.3f},{end_pt[1]:.3f},{z_clear:.3f}), "
            f"vWeldSlow, fine, {tool_name}\\WObj:={wobj_name};"
        )
        lines.append("")

    lines += ["  ENDPROC", "ENDMODULE"]

    with open(out_mod, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[OK] 生成 RAPID 模块: {os.path.abspath(out_mod)}")


# =========================== 主程序 ===========================
if __name__ == '__main__':
    input_path = r"C:\Users\32632\Desktop\FD\IMG\dxf\GOOD_UOW_TEMPLATE_LAYERED_DECORATIVE.dxf"   # 可为 .png / .jpg / .svg / .dxf
    input_type = "auto"                                     # auto / image / svg / dxf
    use_curvature_corners = True
    use_path_reordering = True
    # 图片参数
    use_otsu = True
    use_adaptive = False
    adaptive_block = 31
    adaptive_C = 5
    min_component_area = 200
    open_kernel = 3
    close_kernel = 1

    # 轮廓过滤参数
    retr_mode = 'CCOMP'
    min_outer_area = 150.0
    min_hole_area = 6.0
    min_arc_len = 30.0

    # SVG参数
    svg_sample_step = 0.01
    svg_simplify = False
    svg_simplify_epsilon = 0.01

    # DXF参数
    dxf_sample_step = 0.01
    dxf_simplify = False
    dxf_simplify_epsilon = 0.01
    dxf_flip_y = True
    dxf_layers = ["ORNAMENT_OUTLINE", "INNER_DETAIL"]
    dxf_allowed_types = ["LINE", "CIRCLE", "ARC","LWPOLYLINE", "POLYLINE","SPLINE", "ELLIPSE"]
    dxf_explode_insert = True

    # 导出参数
    export_base = "uow_coords"
    max_cur_corners = None
    close_loop = True

    # RAPID参数
    mm_per_px =1
    y_up = True
    z_draw = 0.0
    z_clear = 10.0
    tool_name = "MyTool"
    wobj_name = "wobj0"
    module_name = "DrawFromCSV"
    max_segment_len_mm = 2.0
    weld_speed_fast = 80.0
    weld_speed_mid = 45.0
    weld_speed_slow = 20.0
    travel_speed = 150.0

    paths = load_input_as_paths(
        input_path=input_path,
        input_type=input_type,
        svg_sample_step=svg_sample_step,
        svg_simplify=svg_simplify,
        svg_simplify_epsilon=svg_simplify_epsilon,
        dxf_sample_step=dxf_sample_step,
        dxf_simplify=dxf_simplify,
        dxf_simplify_epsilon=dxf_simplify_epsilon,
        dxf_flip_y=dxf_flip_y,
        dxf_layers=dxf_layers,
        dxf_allowed_types=dxf_allowed_types,
        dxf_explode_insert=dxf_explode_insert,
        retr_mode=retr_mode,
        min_outer_area=min_outer_area,
        min_hole_area=min_hole_area,
        min_arc_len=min_arc_len,
        use_otsu=use_otsu,
        use_adaptive=use_adaptive,
        adaptive_block=adaptive_block,
        adaptive_C=adaptive_C,
        min_component_area=min_component_area,
        open_kernel=open_kernel,
        close_kernel=close_kernel,
        max_cur_corners=max_cur_corners,
        use_curvature_corners=use_curvature_corners,
        use_path_reordering=use_path_reordering
    )

    render_keypoints_image(
        paths,
        out_size=(1600, 1200),
        padding=80,
        point_radius=2,
        point_color=(0, 0, 0),
        bg_color=(255, 255, 255),
        connect=False,
        close_loop=close_loop,
        resample_step_px=4,
        antialias=True,
        save_path="keypoints_render.png",
        show_window=True
    )

    export_all_coordinates(
        paths,
        base_name=export_base,
        close_loop=close_loop,
        grid_step_px=5
    )

    generate_rapid_from_csv(
        csv_path=f"{export_base}_paths_with_pen.csv",
        out_mod="DrawFromCSV.mod",
        mm_per_px=mm_per_px,
        y_up=y_up,
        z_draw=z_draw,
        z_clear=z_clear,
        tool_name=tool_name,
        wobj_name=wobj_name,
        module_name=module_name,
        max_segment_len_mm=max_segment_len_mm,
        weld_speed_fast=weld_speed_fast,
        weld_speed_mid=weld_speed_mid,
        weld_speed_slow=weld_speed_slow,
        travel_speed=travel_speed
    )

    cv2.destroyAllWindows()