"""
長城角度 Web App — Gamma 版
輸入：STL（上下顎骨 + 植體 + INDEX）
輸出：JSON + 3 份 STL（顎骨 / 植體 / 演算法支台齒）
"""
import os, io, base64, traceback
import numpy as np, trimesh
from flask import Flask, request, jsonify, render_template
import gamma_algorithm as ga
from gamma_algorithm import (select_abutment_angles, pairwise_max_angle,
                              compute_abutment_axis)

# ── Render 友好的速度設定（比預設快 ~4×，精度略降）──
ga.OPTIM_TRIALS_GREEDY = 15
ga.OPTIM_TRIALS_ENUM   =  5
ga.TOP_K_COMBOS        = 20

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 60 * 1024 * 1024   # 60 MB

# ────────────────────────────────────────────────
# 幾何工具
# ────────────────────────────────────────────────

def get_geom(comp):
    v = comp.vertices
    c = v.mean(0)
    ax = np.linalg.eigh(np.cov((v - c).T))[1][:, -1]
    proj = (v - c) @ ax
    h = proj.max() - proj.min()
    r = np.linalg.norm(v - c - np.outer(proj, ax), axis=1)
    return {
        'center': c, 'axis': ax,
        'h': float(h), 'd': float(2 * r.mean()),
        'cv': float(r.std() / (r.mean() + 1e-9)),
        'mesh': comp
    }


def simplify_mesh(mesh, target_faces=8000):
    """Decimate high-poly mesh for lightweight web transfer."""
    n = len(mesh.faces)
    if n <= target_faces:
        return mesh
    try:
        import fast_simplification
        reduction = max(0.1, min(0.99, 1.0 - target_faces / n))
        pts   = mesh.vertices.astype(np.float32)
        faces = mesh.faces.astype(np.int32)
        pts_out, faces_out = fast_simplification.simplify(pts, faces,
                                                          target_reduction=reduction)
        return trimesh.Trimesh(vertices=pts_out, faces=faces_out)
    except Exception:
        # fallback: uniform face subsampling
        step = max(1, n // target_faces)
        new_faces = mesh.faces[::step]
        unique = np.unique(new_faces)
        vm = {int(v): i for i, v in enumerate(unique)}
        new_verts = mesh.vertices[unique]
        new_faces_r = np.array([[vm[int(v)] for v in f] for f in new_faces])
        return trimesh.Trimesh(vertices=new_verts, faces=new_faces_r)


def meshes_to_b64(meshes, simplify_faces=None):
    if not meshes:
        return None
    processed = [simplify_mesh(m, simplify_faces) if simplify_faces else m
                 for m in meshes]
    combined = trimesh.util.concatenate(processed)
    buf = io.BytesIO()
    combined.export(buf, file_type='stl')
    return base64.b64encode(buf.getvalue()).decode()


def create_abutment(impl_center, impl_ax, impl_h, abut_ax, is_upper,
                    radius=1.5, length=50):
    """
    支台齒圓柱體：從植體平台端延伸，方向 = abut_ax（上顎反向）。
    """
    impl_n = impl_ax / np.linalg.norm(impl_ax)
    abut_n = abut_ax / np.linalg.norm(abut_ax)

    # 植體平台（冠方端）位置，確保方向朝向口腔
    if is_upper:
        platform = impl_center - (impl_h / 2) * impl_n   # 上顎：冠方在下
        direction = -abut_n if abut_n[2] >= 0 else abut_n # 確保 z < 0（向下）
    else:
        platform = impl_center + (impl_h / 2) * impl_n   # 下顎：冠方在上
        direction = abut_n if abut_n[2] >= 0 else -abut_n # 確保 z > 0（向上）

    cyl_center = platform + (length / 2) * direction
    cyl = trimesh.creation.cylinder(radius=radius, height=length, sections=36)

    # 旋轉 Z 軸對齊 direction
    z = np.array([0., 0., 1.])
    d = direction / np.linalg.norm(direction)
    if np.allclose(d, z):
        rot = np.eye(4)
    elif np.allclose(d, -z):
        rot = trimesh.transformations.rotation_matrix(np.pi, [1., 0., 0.])
    else:
        ax2 = np.cross(z, d); ax2 /= np.linalg.norm(ax2)
        ang = np.arccos(np.clip(np.dot(z, d), -1., 1.))
        rot = trimesh.transformations.rotation_matrix(ang, ax2)

    T = trimesh.transformations.translation_matrix(cyl_center)
    cyl.apply_transform(T @ rot)
    return cyl


# ────────────────────────────────────────────────
# 路由
# ────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        if 'stl' not in request.files:
            return jsonify({'error': '請上傳 STL 檔案'}), 400

        raw_bytes = request.files['stl'].read()
        jaw_type = request.form.get('jaw_type', 'auto')  # 'upper' / 'lower' / 'auto'
        mesh = trimesh.load(io.BytesIO(raw_bytes), force='mesh', file_type='stl')
        # 大檔案預先降採樣（上限 300K faces），避免 split() OOM
        if len(mesh.faces) > 300000:
            mesh = simplify_mesh(mesh, target_faces=300000)

        # ── 大檔案預降採樣：超過 15 萬面先整體壓縮，避免 OOM ──
        PRE_DECIMATE_LIMIT = 150_000
        if len(mesh.faces) > PRE_DECIMATE_LIMIT:
            try:
                import fast_simplification as _fs
                _r = max(0.1, min(0.98, 1.0 - PRE_DECIMATE_LIMIT / len(mesh.faces)))
                _pts, _fcs = _fs.simplify(
                    mesh.vertices.astype(np.float32),
                    mesh.faces.astype(np.int32),
                    target_reduction=float(_r)
                )
                mesh = trimesh.Trimesh(vertices=_pts, faces=_fcs)
            except Exception:
                pass   # 壓縮失敗就繼續用原始 mesh

        comps = mesh.split(only_watertight=False)

        idx_ref = None
        implants = []
        jaw_comps = []

        for c in comps:
            if len(c.vertices) < 4:   # 只跳過完全退化的（< 1 個三角形）
                continue
            g = get_geom(c)
            h, d, cv = g['h'], g['d'], g['cv']
            if cv > 0.15:
                jaw_comps.append(g)
            elif 32 < h < 42 and 4 < d < 7:
                idx_ref = g
            elif 15 < h < 32 and 3 < d < 5.5:
                implants.append(g)
            else:
                jaw_comps.append(g)   # 不符合植體/INDEX → 歸入顎骨

        if not idx_ref:
            index_az   = request.form.get('index_az')
            index_tilt = request.form.get('index_tilt')
            if index_az is None or index_tilt is None:
                # No INDEX in STL and no user direction → return preview for user to specify
                impl_b64 = None
                jaw_b64  = None
                try:
                    impl_meshes = [g['mesh'] for g in implants if g.get('mesh') is not None]
                    if impl_meshes:
                        combined = trimesh.util.concatenate(impl_meshes) if len(impl_meshes) > 1 else impl_meshes[0]
                        buf = io.BytesIO(); combined.export(buf, file_type='stl')
                        impl_b64 = base64.b64encode(buf.getvalue()).decode()
                    jaw_meshes = [g['mesh'] for g in jaw_comps if g.get('mesh') is not None]
                    if jaw_meshes:
                        jm = trimesh.util.concatenate(jaw_meshes) if len(jaw_meshes) > 1 else jaw_meshes[0]
                        jm = simplify_mesh(jm, target_faces=8000)
                        buf2 = io.BytesIO(); jm.export(buf2, file_type='stl')
                        jaw_b64 = base64.b64encode(buf2.getvalue()).decode()
                except Exception:
                    pass
                return jsonify({'needs_index': True, 'implant_stl': impl_b64, 'jaw_preview_stl': jaw_b64})
            else:
                # Build synthetic idx_ref from user-specified angles
                import math as _math
                az_r   = _math.radians(float(index_az))
                tilt_r = _math.radians(float(index_tilt))
                ix_vec = np.array([
                    _math.sin(az_r) * _math.sin(tilt_r),
                    -_math.cos(az_r) * _math.sin(tilt_r),
                    _math.cos(tilt_r)
                ])
                if ix_vec[2] < 0: ix_vec = -ix_vec
                ix_vec = ix_vec / np.linalg.norm(ix_vec)
                idx_ref = {'center': np.zeros(3), 'axis': ix_vec, 'h': 37, 'd': 5, 'cv': 0.01, 'mesh': None}
        if not implants:
            return jsonify({'error': '找不到植體（h=15–32 mm, d=3–5.5 mm）'}), 400

        # 依牙弓方向（XY 最近鄰）排序
        cs = [g['center'] for g in implants]
        start = min(range(len(cs)), key=lambda i: cs[i][0])
        order = [start]
        rem = set(range(len(implants))) - {start}
        while rem:
            last = order[-1]
            nxt = min(rem, key=lambda i: np.linalg.norm(cs[i][:2] - cs[last][:2]))
            order.append(nxt)
            rem.remove(nxt)
        ordered = [implants[i] for i in order]

        # INDEX 軸（normalized 朝上）
        ix = idx_ref['axis'].copy()
        ix = ix if ix[2] > 0 else -ix

        impl_axes   = []
        raw_angles  = []
        is_upper_list = []

        # 判斷上下顎
        if jaw_type == 'upper':
            jaw_type_resolved = {i: True for i in range(len(ordered))}
        elif jaw_type == 'lower':
            jaw_type_resolved = {i: False for i in range(len(ordered))}
        else:
            # 自動偵測：以所有植體中心 Z 值中位數為分界
            all_z = [g['center'][2] for g in ordered]
            z_mid = float(np.median(all_z))
            jaw_type_resolved = {i: bool(ordered[i]['center'][2] > z_mid)
                                  for i in range(len(ordered))}
            # 若全部在中位數同側（單顎），再用顎骨距離輔助
            if len(set(jaw_type_resolved.values())) == 1 and jaw_comps:
                for i, ig in enumerate(ordered):
                    dists = [np.linalg.norm(j['center'] - ig['center']) for j in jaw_comps]
                    nj = jaw_comps[np.argmin(dists)]
                    jaw_type_resolved[i] = bool(nj['center'][2] > ig['center'][2])

        for i, ig in enumerate(ordered):
            ax = ig['axis'].copy()
            ax = ax if ax[2] > 0 else -ax
            raw = float(np.degrees(np.arccos(np.clip(abs(np.dot(ax, ix)), 0., 1.))))
            is_upper = jaw_type_resolved[i]

            impl_axes.append(ax)
            raw_angles.append(raw)
            is_upper_list.append(is_upper)

        # ── 保零窮舉法 ──
        result = select_abutment_angles(impl_axes, ix, raw_angles)
        angles      = result['angles']
        max_pw      = float(result['max_pairwise'])
        method      = result['method']
        abut_axes   = result['abut_axes']

        # ── 生成支台齒 STL ──
        abut_meshes = []
        for i, ig in enumerate(ordered):
            m = create_abutment(
                ig['center'], impl_axes[i], ig['h'],
                abut_axes[i], is_upper_list[i]
            )
            abut_meshes.append(m)

        # ── 組合輸出 STL（顎骨+植體+支台齒）──
        jaw_meshes  = [g['mesh'] for g in jaw_comps]
        impl_meshes = [g['mesh'] for g in ordered]

        details = [
            {
                'implant_no': i + 1,
                'raw': round(raw_angles[i], 1),
                'angle': angles[i],
                'is_upper': is_upper_list[i],
            }
            for i in range(len(ordered))
        ]

        return jsonify({
            'success':     True,
            'n_implants':  len(ordered),
            'max_pairwise': round(max_pw, 2),
            'triggered':   method == 'enumeration',
            'details':     details,
            # 前端用原始上傳 mesh 顯示顎骨（已在瀏覽器端），不需傳輸 jaw_stl
            'implant_stl': meshes_to_b64(impl_meshes),
            'abutment_stl':meshes_to_b64(abut_meshes),
        })

    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
