#!/usr/bin/env python3
"""Independent Cycles ground truth for lens-ghost positions and shapes (validation only).

    python scripts/cycles_glass_ground_truth.py --angles 10 --budget-s 240

Plain Python launches Blender 5.3 headless on this same file (stage 1: build the lens as real glass, shoot
photons) and then analyses the result with numpy/scipy (stage 2: EXR, PNG, ghost JSON). Reads ONLY
research/lens/prescription.json; imports nothing from src/physical_lens_flare.

Method: a forward Sun-lamp render finds a 2-reflection ghost with probability ~1e-8 per path, so we reverse it.
Specular glass paths and Fresnel splitting are reciprocal: an orthographic camera looks along the light direction
d = (sin t, 0, cos t) through the lens, 1 spp, so each pixel is one photon that Cycles splits by true Fresnel R/T
at every surface (Glass BSDF, roughness 0). The sensor plane is an emitter that writes its world position and its
glossy depth (= number of reflections) into the pixel colour; histogramming the landings gives the irradiance map.
Lens: one open spherical-cap sheet per surface (a cemented interface = one sheet with the relative IOR; Cycles
has no nested media), black absorbers for rims, barrel, body and a 9-blade rounded iris. Frame: lens frame, +z
to the sensor, +x right, +y up (EXR row 0 = +y); a source at +t images at x = +EFL tan t (distortion aside).
"""
from __future__ import annotations

import argparse, json, math, os, struct, subprocess, sys, time
from pathlib import Path

import numpy as np

try:
    import bpy
    from mathutils import Matrix, Vector
except ImportError:  # plain Python: driver + analysis only
    bpy = None

ROOT = Path(__file__).resolve().parents[1]
BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
SENS_W, SENS_H, PITCH = 36.0, 20.25, 0.01875  # sensor window and pixel pitch, mm
WIDE_HALF, WIDE_BIN = 45.0, 0.1               # wide-field histogram: +-45 mm in 0.1 mm bins
YOFF, GDSTEP = 100.0, 400.0                   # emitter colour: R = x+100+400*glossy_depth, G = y+100, B = 1
# ghost detection on the wide histogram: union footprint = smoothed density >= THR photons/bin (>= MIN_BINS bins);
# compact ghosts = white top-hat (opening COMPACT_BINS) >= max(COMPACT_ABS, COMPACT_REL x background), each cut at
# CUT x its own peak, solidity >= MIN_SOL; both kinds need >= MIN_ENERGY of the primary energy
THR, MIN_BINS, COMPACT_BINS, COMPACT_REL, COMPACT_ABS, MIN_SOL, MIN_ENERGY, CUT = 0.3, 20, 61, 1.0, 5.0, 0.6, 1e-4, 0.2

def tag_of(angle):
    return f"{angle:02.0f}" if float(angle).is_integer() else f"{angle:g}"

# ----------------------------------------------------------------------------- lens (pure python, JSON only)
def load_lens(path):
    p = json.load(open(path))
    z, n_prev, S = 0.0, 1.0, []
    for s in p["surfaces"]:
        S.append(dict(z=z, R=s["R_mm"], a=s["semi_diam_mm"], n0=n_prev, n1=s["nd"], stop=s["is_stop"], label=s["label"]))
        n_prev, z = s["nd"], z + s["t_mm"]
    return p, S, z  # z = image plane

def sag(R, r):
    return 0.0 * np.asarray(r, float) if R is None else r * r / (R * (1.0 + np.sqrt(1.0 - (r / R) ** 2)))

def iris_rho(phi, r_in, rot_deg, n=9, ratio=7.2):
    """Radius of the rounded convex n-gon (intersection of n discs of radius ratio*r_in) along angle phi.
    r_in = inradius (distance to each blade-edge centre); blade-edge centres at rot + 360/n*k degrees."""
    Rb, k = ratio * r_in, np.arange(n)
    ang = math.radians(rot_deg) + 2 * math.pi * k / n
    cx, cy = -(Rb - r_in) * np.cos(ang), -(Rb - r_in) * np.sin(ang)
    uc = np.cos(phi)[:, None] * cx + np.sin(phi)[:, None] * cy
    return (uc + np.sqrt(uc ** 2 - (cx ** 2 + cy ** 2) + Rb ** 2)).min(axis=1)

def chief_x(S, z_img, theta_deg, pair=None):
    """Own exact meridional chief ray (first stop crossing at x = 0) -> landing x on the image plane (mm), None if the
    path is invalid (miss / TIR). pair=(i, j), i<j: 2-reflection ghost, reflect at j then at i; None = primary."""
    th, N = math.radians(theta_deg), len(S)
    d0 = np.array([math.sin(th), 0.0, math.cos(th)])
    if pair is None:
        order, refl = [(k, 1) for k in range(N)], ()
    else:
        i, j = pair
        order = [(k, 1) for k in range(j + 1)] + [(k, -1) for k in range(j - 1, i - 1, -1)] + [(k, 1) for k in range(i + 1, N)]
        refl = (j, 2 * j - i)  # positions in `order` of the two reflections

    def trace(x0):
        P, D, xs = np.array([x0, 0.0, -1.0]), d0.copy(), None
        for pos, (k, f) in enumerate(order):
            s = S[k]
            if s["R"] is None:  # the stop: flat, no refraction
                P = P + (s["z"] - P[2]) / D[2] * D
                xs = P[0] if xs is None else xs
                continue
            R, C = s["R"], np.array([0.0, 0.0, s["z"] + s["R"]])
            b = (P - C) @ D
            disc = b * b - (P - C) @ (P - C) + R * R
            if disc < 0:
                return None, None
            t = next((t for t in sorted((-b - math.sqrt(disc), -b + math.sqrt(disc)))
                      if t > 1e-9 and (P[2] + t * D[2] - C[2]) * R < 0), None)  # root on the vertex-side cap
            if t is None:
                return None, None
            P = P + t * D
            N_ = (P - C) / R
            N_ = -N_ if N_ @ D > 0 else N_
            if pos in refl:
                D = D - 2 * (D @ N_) * N_
            else:
                eta, ci = (s["n0"] / s["n1"] if f > 0 else s["n1"] / s["n0"]), -N_ @ D
                kk = 1 - eta * eta * (1 - ci * ci)
                if kk < 0:
                    return None, None
                D = eta * D + (eta * ci - math.sqrt(kk)) * N_
            D /= np.linalg.norm(D)
        return (xs, (P + (z_img - P[2]) / D[2] * D)[0]) if D[2] > 0 else (None, None)

    from scipy.optimize import brentq
    x0s = np.arange(-19.0, 19.01, 0.2)  # entry x (front semi-diameter is 19.6): scan for the stop-crossing sign change
    f = [trace(x)[0] for x in x0s]
    for xa, xb, fa, fb in zip(x0s, x0s[1:], f, f[1:]):
        if fa is not None and fb is not None and fa * fb <= 0:
            try:
                return trace(brentq(lambda x: trace(x)[0], xa, xb, xtol=1e-13))[1]
            except TypeError:  # path became invalid inside the bracket
                continue
    return None

# ----------------------------------------------------------------------------- stage 1: Blender
def ring(r, z, n):
    p = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([r * np.cos(p), r * np.sin(p), np.full(n, float(z))], -1)

def strip(A, B):
    n = len(A)
    j, j1 = np.arange(n), (np.arange(n) + 1) % n
    return np.concatenate([A, B]), np.concatenate([np.stack([j, j1, n + j1], -1), np.stack([j, n + j1, n + j], -1)])

def cap(R, a, zv, flip, step, nphi):
    """Spherical cap (vertex at zv, radius R, clear radius a) as polar-grid triangles; flip -> normal -z."""
    nr = int(math.ceil(a / step))
    rho = np.linspace(0, a, nr + 1)[1:]
    phi = np.linspace(0, 2 * math.pi, nphi, endpoint=False)
    X, Y = rho[:, None] * np.cos(phi), rho[:, None] * np.sin(phi)
    V = np.concatenate([[[0, 0, zv]], np.stack([X, Y, zv + sag(R, rho)[:, None] + 0 * X], -1).reshape(-1, 3)])
    j, I = np.arange(nphi), np.arange(nr - 1)[:, None]
    idx = lambda i, jj: 1 + i * nphi + (jj % nphi)
    a0, b0, c0, d0 = idx(I, j), idx(I, j + 1), idx(I + 1, j + 1), idx(I + 1, j)
    T = np.concatenate([np.stack([0 * j, idx(0, j), idx(0, j + 1)], -1),
                        np.stack([a0, c0, b0], -1).reshape(-1, 3), np.stack([a0, d0, c0], -1).reshape(-1, 3)])  # CCW seen from +z, like the fan
    return V, (T[:, ::-1] if flip else T)

def add_obj(name, V, T, mat):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.vertices.foreach_set("co", np.ascontiguousarray(V, np.float32).ravel())
    me.loops.add(3 * len(T)); me.loops.foreach_set("vertex_index", np.ascontiguousarray(T, np.int32).ravel())
    me.polygons.add(len(T)); me.polygons.foreach_set("loop_start", np.arange(0, 3 * len(T), 3, dtype=np.int32))
    me.update(); me.shade_smooth(); me.materials.append(mat)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, me))

def mat(name, node, **inp):
    m = bpy.data.materials.new(name); m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    N.clear(); n = N.new(node)
    for k, v in inp.items():
        n.inputs[k].default_value = v
    L.new(n.outputs[0], N.new("ShaderNodeOutputMaterial").inputs[0])
    return m, n

def mat_sensor():
    m, e = mat("sensor_code", "ShaderNodeEmission")
    nt = m.node_tree; N = nt.nodes
    sep = N.new("ShaderNodeSeparateXYZ"); nt.links.new(N.new("ShaderNodeNewGeometry").outputs["Position"], sep.inputs[0])
    gd = N.new("ShaderNodeMath"); gd.operation = "MULTIPLY"; gd.inputs[1].default_value = GDSTEP
    nt.links.new(N.new("ShaderNodeLightPath").outputs["Glossy Depth"], gd.inputs[0])
    rx = N.new("ShaderNodeMath"); rx.operation = "ADD"
    nt.links.new(sep.outputs["X"], rx.inputs[0]); nt.links.new(gd.outputs[0], rx.inputs[1])
    rx2 = N.new("ShaderNodeMath"); rx2.operation = "ADD"; rx2.inputs[1].default_value = YOFF
    nt.links.new(rx.outputs[0], rx2.inputs[0])
    gy = N.new("ShaderNodeMath"); gy.operation = "ADD"; gy.inputs[1].default_value = YOFF
    nt.links.new(sep.outputs["Y"], gy.inputs[0])
    c = N.new("ShaderNodeCombineXYZ"); c.inputs["Z"].default_value = 1.0
    nt.links.new(rx2.outputs[0], c.inputs["X"]); nt.links.new(gy.outputs[0], c.inputs["Y"])
    nt.links.new(c.outputs[0], e.inputs["Color"])
    return m

def build_lens(a, S, z_img, r_stop):
    opt, nphi = [s for s in S if not s["stop"]], a.n_phi
    for s in opt:  # one sheet per surface; normal faces the lower-index side, IOR = ratio >= 1
        V, T = cap(s["R"], s["a"], s["z"], s["n1"] > s["n0"], a.mesh_step, nphi)
        m, g = mat(s["label"], "ShaderNodeBsdfGlass", IOR=max(s["n0"], s["n1"]) / min(s["n0"], s["n1"]), Roughness=0.0)
        g.distribution = "GGX"
        add_obj(s["label"], V, T, m)
    black = mat("absorber", "ShaderNodeEmission", Strength=0.0)[0]  # no closure: the ray dies
    rim = lambda s: s["z"] + float(sag(s["R"], s["a"]))
    for s, t in zip(opt[:-1], opt[1:]):  # blackened rim of every glass element
        if s["n1"] > 1.0:
            add_obj("wall_" + s["label"], *strip(ring(s["a"], rim(s), nphi), ring(t["a"], rim(t), nphi)), black)
    f, l = opt[0], opt[-1]
    RB, RBODY = max(s["a"] for s in opt) + 0.8, 1.5 * WIDE_HALF
    for nm, A, B in (("front_plate", ring(f["a"], rim(f), nphi), ring(RB, rim(f), nphi)),
                     ("barrel", ring(RB, rim(f), nphi), ring(RB, rim(l), nphi)),
                     ("rear_plate", ring(l["a"], rim(l), nphi), ring(RBODY, rim(l), nphi)),
                     ("body", ring(RBODY, rim(l), nphi), ring(RBODY, z_img, nphi))):
        add_obj(nm, *strip(A, B), black)
    zs = next(s["z"] for s in S if s["stop"])
    ph = np.linspace(0, 2 * math.pi, 9 * 128, endpoint=False)
    rho = iris_rho(ph, r_stop, a.iris_rot_deg)
    add_obj("iris", *strip(np.stack([rho * np.cos(ph), rho * np.sin(ph), np.full(len(ph), zs)], -1), ring(RB, zs, len(ph))), black)
    q = RBODY
    add_obj("sensor", np.array([[-q, -q, z_img], [q, -q, z_img], [q, q, z_img], [-q, q, z_img]]), np.array([[0, 1, 2], [0, 2, 3]]), mat_sensor())

def setup_render(a, N):
    sc = bpy.context.scene
    r, cy = sc.render, sc.cycles
    r.engine, r.resolution_x, r.resolution_y, r.resolution_percentage = "CYCLES", N, N, 100
    r.use_persistent_data = True
    r.filepath = str(a.tmp)
    r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
    r.image_settings.color_mode, r.image_settings.exr_codec = "RGBA", "NONE"
    cy.samples, cy.use_adaptive_sampling, cy.use_denoising, cy.use_animated_seed = 1, False, False, False
    cy.max_bounces, cy.transmission_bounces, cy.glossy_bounces = 64, 48, 4
    cy.diffuse_bounces = cy.volume_bounces = 0
    cy.sample_clamp_direct = cy.sample_clamp_indirect = 0.0
    cy.blur_glossy, cy.caustics_reflective, cy.caustics_refractive = 0.0, True, True
    cy.pixel_filter_type, cy.filter_width = "BOX", 1.0
    sc.view_settings.view_transform, sc.view_settings.look = "Standard", "None"
    cam = bpy.data.cameras.new("pupil"); cam.type, cam.clip_start, cam.clip_end = "ORTHO", 1.0, 1000.0
    co = bpy.data.objects.new("pupil", cam); sc.collection.objects.link(co); sc.camera = co
    prefs = bpy.context.preferences.addons["cycles"].preferences
    used = "CPU"
    for t in {"AUTO": ["OPTIX", "CUDA"], "CPU": []}.get(a.device, [a.device]):
        prefs.compute_device_type = t; prefs.refresh_devices()
        if any(d.type == t for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == t
            used = t
            break
    cy.device = "CPU" if used == "CPU" else "GPU"
    return co, cam, used

def shoot(a, N, seed):
    """One frame = N*N photons (1 spp). Returns pupil row/col (row from bottom), glossy depth, landing x, y (mm)."""
    bpy.context.scene.cycles.seed = seed
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(str(a.tmp), check_existing=False)
    buf = np.empty(N * N * 4, np.float32); img.pixels.foreach_get(buf); bpy.data.images.remove(img)
    px = buf.reshape(-1, 4); w = px[:, 2]; hit = np.flatnonzero(w > 0.5)
    R, G = px[hit, 0] / w[hit], px[hit, 1] / w[hit]
    gd = np.floor(R / GDSTEP).astype(np.int64)
    return hit // N, hit % N, gd, R - GDSTEP * gd - YOFF, G - YOFF

def hist(xs, ys, hx, hy, pitch, nx, ny):
    """Counts of landing points on an nx x ny grid (row 0 = +y top) spanning +-hx, +-hy mm."""
    ix, iy = np.floor((xs + hx) / pitch).astype(np.int64), np.floor((hy - ys) / pitch).astype(np.int64)
    m = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    return np.bincount(iy[m] * nx + ix[m], minlength=nx * ny)

def blender_stage(a):
    P, S, z_img = load_lens(a.presc)
    efl, enp_z = P["paraxial_numpy"]["efl_mm"], P["rayoptics"]["first_order"]["catalogue"]["enp_dist"]
    r_stop = next(s["a"] for s in S if s["stop"]) * 1.4 / a.fnum  # JSON stop radius is the paraxial f/1.4 value
    a_front = next(s["a"] for s in S if not s["stop"])
    N, t0 = a.pupil_px, time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build_lens(a, S, z_img, r_stop)
    co, cam, dev = setup_render(a, N)
    t_build = time.time() - t0
    nw, res = int(2 * WIDE_HALF / WIDE_BIN), bpy.context.scene.render
    for angle in a.angles:
        th = math.radians(angle)
        f, X = Vector((math.sin(th), 0, math.cos(th))), Vector((-math.cos(th), 0, math.sin(th)))
        pose = lambda du, dv: Matrix.Translation(Vector((0, 0, enp_z)) - 60 * f + du * X + Vector((0, dv, 0))) @ Matrix(
            ((X.x, 0, -f.x, 0), (X.y, 1, -f.y, 0), (X.z, 0, -f.z, 0), (0, 0, 0, 1)))
        # scout: one big frame over the whole front aperture; the window is then fitted to where landed photons start,
        # because front-group ghosts (both reflections before the stop) are not limited by the entrance pupil
        W0, N0 = 2 * (a_front + enp_z * math.sin(th) + 1.0), 4096
        res.resolution_x = res.resolution_y = N0
        cam.ortho_scale = W0; co.matrix_world = pose(0, 0)
        rr, cc, gd, _, _ = shoot(a, N0, a.seed0 + 9999)
        u, v = (cc + 0.5) / N0 * W0 - W0 / 2, (rr + 0.5) / N0 * W0 - W0 / 2
        ok = (gd == 0) | (gd == 2)
        uc, vc = float(u[ok].max() + u[ok].min()) / 2, float(v[ok].max() + v[ok].min()) / 2
        W = a.window_mm or float(1.05 * max(np.ptp(u[ok]), np.ptp(v[ok])) + 0.5)
        res.resolution_x = res.resolution_y = N
        cam.ortho_scale = W; co.matrix_world = pose(uc, vc)
        hs = {k: np.zeros(1080 * 1920, np.int64) for k in ("p", "g")}
        hw = {k: np.zeros(nw * nw, np.int64) for k in ("p", "g")}
        mom = {k: np.zeros(5) for k in ("p", "g")}
        by_gd, edge, frames, t_frames, t_loop = {}, 0, 0, [], time.time()
        while True:
            tf = time.time()
            rr, cc, gd, x, y = shoot(a, N, a.seed0 + frames)
            for g, c in zip(*np.unique(gd, return_counts=True)):
                by_gd[int(g)] = by_gd.get(int(g), 0) + int(c)
            k = max(2, N // 100)
            edge += int(((rr < k) | (rr >= N - k) | (cc < k) | (cc >= N - k)).sum())
            for key, sel in (("p", gd == 0), ("g", gd == 2)):
                xs, ys = x[sel], y[sel]
                mom[key] += [len(xs), xs.sum(), ys.sum(), (xs ** 2).sum(), (ys ** 2).sum()]
                hs[key] += hist(xs, ys, SENS_W / 2, SENS_H / 2, PITCH, 1920, 1080)
                hw[key] += hist(xs, ys, WIDE_HALF, WIDE_HALF, WIDE_BIN, nw, nw)
            frames += 1; t_frames.append(time.time() - tf)
            print(f"[blender] angle {angle} frame {frames}: {t_frames[-1]:.1f}s, landed {len(gd)}/{N*N}", flush=True)
            if time.time() - t_loop + 1.1 * t_frames[-1] > a.budget_s:
                break
        meta = dict(angle_deg=angle, fnum=a.fnum, r_stop_mm=r_stop, iris_rot_deg=a.iris_rot_deg, n_blades=9, blade_radius_ratio=7.2,
                    efl_mm=efl, enp_z_mm=enp_z, z_img_mm=z_img, pupil_px=N, window_mm=W, window_center_uv_mm=[uc, vc],
                    scout_window_mm=W0, frames=frames, photons=frames * N * N, dA_mm2=(W / N) ** 2,  # dA_mm2: pupil pixel area of ONE frame
                    photons_by_glossy_depth=by_gd, pupil_edge_hits=edge,
                    t_build_s=t_build, t_frames_s=t_frames, t_render_loop_s=time.time() - t_loop, device=dev,
                    blender=bpy.app.version_string, mesh_step_mm=a.mesh_step, n_phi=a.n_phi,
                    triangles=int(sum(len(o.data.polygons) for o in bpy.data.objects if o.type == "MESH")))
        np.savez_compressed(a.out / f"photons_{tag_of(angle)}.npz", meta=json.dumps(meta),
                            sens_p=hs["p"].reshape(1080, 1920).astype(np.uint32), sens_g=hs["g"].reshape(1080, 1920).astype(np.uint32),
                            wide_p=hw["p"].reshape(nw, nw).astype(np.uint32), wide_g=hw["g"].reshape(nw, nw).astype(np.uint32),
                            mom_p=mom["p"], mom_g=mom["g"])
    if os.path.exists(a.tmp):
        os.remove(a.tmp)

# ----------------------------------------------------------------------------- stage 2: analysis
def write_exr(path, rgb):
    """Minimal uncompressed 32-bit float scanline OpenEXR writer; rgb (H,W,3), row 0 = top."""
    H, W, _ = rgb.shape
    attr = lambda n, t, d: n.encode() + b"\0" + t.encode() + b"\0" + struct.pack("<i", len(d)) + d
    chl = b"".join(c.encode() + b"\0" + struct.pack("<iBBBBii", 2, 0, 0, 0, 0, 1, 1) for c in "BGR") + b"\0"
    box = struct.pack("<iiii", 0, 0, W - 1, H - 1)
    hdr = (struct.pack("<ii", 20000630, 2) + attr("channels", "chlist", chl) + attr("compression", "compression", b"\0")
           + attr("dataWindow", "box2i", box) + attr("displayWindow", "box2i", box) + attr("lineOrder", "lineOrder", b"\0")
           + attr("pixelAspectRatio", "float", struct.pack("<f", 1)) + attr("screenWindowCenter", "v2f", struct.pack("<ff", 0, 0))
           + attr("screenWindowWidth", "float", struct.pack("<f", 1)) + b"\0")
    blk = 8 + 3 * W * 4
    out = [hdr, b"".join(struct.pack("<Q", len(hdr) + 8 * H + y * blk) for y in range(H))]
    for y in range(H):
        out.append(struct.pack("<ii", y, 3 * W * 4) + b"".join(rgb[y, :, c].astype("<f4").tobytes() for c in (2, 1, 0)))
    Path(path).write_bytes(b"".join(out))

def hull_area(mask):
    from scipy.spatial import ConvexHull
    yy, xx = np.nonzero(mask)
    return ConvexHull(np.stack([xx[:, None] + [-.5, .5, -.5, .5], yy[:, None] + [-.5, -.5, .5, .5]], -1).reshape(-1, 2)).volume

def compact_blobs(Hg, size_bins, min_bins, rel=1.0, abs_thr=5.0):
    """Compact bright ghosts (near-focus images of the iris, smaller than size_bins) = white top-hat of the smoothed
    ghost density, kept where it exceeds rel x the local background and abs_thr photons/bin; each blob is cut at CUT x
    of its own peak. Big defocused ghosts stack and cannot be separated without per-path labels: union footprint only."""
    from scipy import ndimage
    Gs = ndimage.gaussian_filter(Hg, 1.0)
    bg = ndimage.grey_opening(Gs, size=(size_bins, size_bins))
    th = Gs - bg
    lab, _ = ndimage.label(th >= np.maximum(abs_thr, rel * bg), np.ones((3, 3)))
    out = []
    for k in range(1, lab.max() + 1):
        comp = lab == k
        if comp.sum() >= min_bins:
            out.append(ndimage.binary_fill_holes(comp & (th >= CUT * th[comp].max())))
    return out

def analyse(a, angle):
    import cv2
    from scipy import ndimage
    tag = tag_of(angle)
    d = np.load(a.out / f"photons_{tag}.npz")
    m = json.loads(str(d["meta"]))
    dA, nw = m["dA_mm2"] / m["frames"], 900  # window area per accumulated photon (counts are summed over all frames)
    P, S, z_img = load_lens(a.presc)
    # --- EXR (sensor window, E/E0 per pixel) and primary spot
    write_exr(a.out / f"angle_{tag}.exr", np.repeat(((d["sens_p"] + d["sens_g"]) * dA / PITCH ** 2).astype(np.float32)[..., None], 3, -1))
    write_exr(a.out / f"angle_{tag}_ghosts.exr", np.repeat((d["sens_g"] * dA / PITCH ** 2).astype(np.float32)[..., None], 3, -1))
    n, sx, sy, sxx, syy = d["mom_p"]
    cx, cy_ = sx / n, sy / n
    efl, th = m["efl_mm"], math.radians(angle)
    xch = chief_x(S, z_img, angle)
    prim = dict(centroid_mm=[cx, cy_], rms_mm=[math.sqrt(sxx / n - cx ** 2), math.sqrt(syy / n - cy_ ** 2)], photons=int(n),
                energy_E0mm2=n * dA, efl_tan_mm=efl * math.tan(th), chief_ray_exact_mm=xch,
                distortion_pct_exact_chief_vs_efl_tan=100 * (xch / (efl * math.tan(th)) - 1) if angle else 0.0,
                centroid_minus_chief_mm=cx - xch)
    # --- independent numpy chief-ray landing of every 2-reflection surface pair (labels the compact ghosts)
    pairs = [dict(pair=[S[i]["label"], S[j]["label"]], x_mm=x) for i in range(len(S)) for j in range(i + 1, len(S))
             if not (S[i]["stop"] or S[j]["stop"]) and (x := chief_x(S, z_img, angle, (i, j))) is not None]
    # --- ghost detection on the wide 0.1 mm histogram (2-reflection photons only; primary is already separated)
    Hg = d["wide_g"].astype(float)
    xs_c = -WIDE_HALF + WIDE_BIN * (np.arange(nw) + 0.5)
    X, Y = np.meshgrid(xs_c, -xs_c)
    union, nu = ndimage.label(ndimage.gaussian_filter(Hg, 2.0) >= THR, np.ones((3, 3)))
    cand = [("union", union == k) for k in range(1, nu + 1)] + [("compact", m) for m in compact_blobs(Hg, COMPACT_BINS, 4, COMPACT_REL, COMPACT_ABS)]
    ghosts, masks = [], []
    for kind, mask in cand:
        mask = ndimage.binary_fill_holes(mask)
        ph = Hg[mask].sum()
        if ph < MIN_ENERGY * n or mask.sum() < (MIN_BINS if kind == "union" else 4):
            continue
        ys_, xs_ = np.nonzero(mask)
        bb = [float(xs_c[xs_.min()] - WIDE_BIN / 2), float(-xs_c[ys_.max()] - WIDE_BIN / 2),
              float(xs_c[xs_.max()] + WIDE_BIN / 2), float(-xs_c[ys_.min()] + WIDE_BIN / 2)]  # xmin, ymin, xmax, ymax
        sol = mask.sum() / hull_area(mask) if mask.sum() > 3 else 0.0
        if kind == "compact" and sol < MIN_SOL:
            continue
        onsens = mask & (np.abs(X) <= SENS_W / 2) & (np.abs(Y) <= SENS_H / 2)
        ghosts.append(dict(
            kind=kind, centroid_mm=[float((X * Hg)[mask].sum() / ph), float((Y * Hg)[mask].sum() / ph)],
            area_mm2=float(mask.sum() * WIDE_BIN ** 2),
            bbox_mm=bb,
            solidity=float(sol), photons_inside=int(ph), energy_rel_primary=float(ph / n),
            mean_E_over_E0=float(ph * dA / (mask.sum() * WIDE_BIN ** 2)), fraction_area_on_sensor=float(onsens.sum() / mask.sum()),
            mask_index=len(masks)))
        if kind == "compact" and bb[1] <= 0 <= bb[3]:  # blob on the meridional axis: nearest numpy 2-reflection chief landing
            q, cxg = min(pairs, key=lambda q: abs(q["x_mm"] - ghosts[-1]["centroid_mm"][0])), ghosts[-1]["centroid_mm"][0]
            ghosts[-1]["pair_nearest"] = dict(pair=q["pair"], chief_x_mm=q["x_mm"], centroid_minus_chief_mm=cxg - q["x_mm"],
                                              chief_inside_bbox_pm0p2mm=bool(bb[0] - .2 <= q["x_mm"] <= bb[2] + .2))
        masks.append(mask)
    order = sorted(range(len(ghosts)), key=lambda i: (ghosts[i]["kind"] != "compact", -ghosts[i]["photons_inside"]))
    ghosts = [dict(ghosts[i], rank=r) for r, i in enumerate(order)]
    np.savez_compressed(a.out / f"ghosts_{tag}_masks.npz", masks=np.array(masks), grid=np.array([WIDE_HALF, WIDE_BIN]),
                        note="masks[k][row, col]: x = -45 + 0.1*(col+.5), y = +45 - 0.1*(row+.5) mm (lens frame); k = mask_index")
    # --- sanity checks
    fl = np.flipud(Hg)  # y -> -y about the source axis (y = 0 line through the primary)
    ok = (Hg + fl) >= 10
    uni = np.any(masks, 0) if masks else np.zeros_like(Hg, bool)
    axis = [g["pair_nearest"]["chief_inside_bbox_pm0p2mm"] for g in ghosts if "pair_nearest" in g]
    checks = dict(
        primary_vs_exact_chief_ray_mm=prim["centroid_minus_chief_mm"], primary_y_mm=cy_,
        pass_primary_within_0p05mm=bool(abs(prim["centroid_minus_chief_mm"]) < 0.05 and abs(cy_) < 0.01),
        mirror_y_chi2_per_dof=float(((Hg - fl) ** 2 / np.maximum(Hg + fl, 1))[ok].sum() / max(ok.sum(), 1)),
        mirror_y_support_iou=float((uni & np.flipud(uni)).sum() / max((uni | np.flipud(uni)).sum(), 1)),
        pupil_window_edge_photons=m["pupil_edge_hits"], photons_by_glossy_depth=m["photons_by_glossy_depth"],
        compact_ghosts_on_axis_with_numpy_pair_match="%d/%d" % (sum(axis), len(axis)))
    with open(a.out / f"ghosts_{tag}.json", "w") as fh:
        json.dump(dict(meta=m, primary=prim, ghosts=ghosts, checks=checks, pair_chief_landings_x_mm=pairs,
                   detection=dict(grid="wide 900x900, 0.1 mm bins, +-45 mm",
                                  union="connected components of ghost density (Gaussian sigma 2 bins) >= %g photons/bin" % THR,
                                  compact="white top-hat (opening %d bins = %.1f mm) of density (sigma 1 bin), >= max(%g photons/bin, %g x background), cut at %g x peak, solidity >= %g" % (COMPACT_BINS, COMPACT_BINS * WIDE_BIN, COMPACT_ABS, COMPACT_REL, CUT, MIN_SOL),
                                  note="overlapping defocused ghosts are NOT separated (needs per-path labels); photons_inside counts all photons in the mask, overlaps included",
                                  min_energy_rel_primary=MIN_ENERGY, min_bins=MIN_BINS),
                   frame="lens frame, mm; +x right, +y up; light d=(sin t,0,cos t) -> primary at x=+EFL*tan(t)",
                   units="E/E0 = irradiance relative to the incident collimated beam = counts x dA / pixel area, dA = dA_mm2/frames; energy_E0mm2 = counts x dA"), fh, indent=1)
    # --- view PNG: left = total log-exposure (8 decades), right = 2-reflection ghosts only (4 decades) + outlines
    def logimg(H, dec):
        Es = cv2.GaussianBlur(H.astype(np.float32), (0, 0), 1.2)
        return cv2.cvtColor((np.clip(np.log10(np.maximum(Es, 1e-30) / Es.max()) / dec + 1, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    L, Rr = logimg(d["wide_p"].astype(float) + Hg, 8.0), logimg(Hg, 4.0)
    pix = lambda x, y: (int((x + WIDE_HALF) / WIDE_BIN), int((WIDE_HALF - y) / WIDE_BIN))
    for img in (L, Rr):
        cv2.rectangle(img, pix(-SENS_W / 2, SENS_H / 2), pix(SENS_W / 2, -SENS_H / 2), (255, 255, 0), 1)
        cv2.drawMarker(img, pix(cx, cy_), (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
    for g, mk in zip(ghosts, [masks[g["mask_index"]] for g in ghosts]):
        cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(Rr, cs, -1, (0, 200, 0) if g["kind"] == "compact" else (0, 200, 255), 1)
        if g["kind"] == "compact":
            cv2.putText(Rr, str(g["rank"]), (pix(*g["centroid_mm"])[0] - 4, pix(*g["centroid_mm"])[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    for img, txt in ((L, f"{angle:g} deg  total, 8 decades, cyan=36x20.25 sensor"), (Rr, "2-reflection ghosts, 4 decades, outlines + rank")):
        cv2.putText(img, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(str(a.out / f"angle_{tag}_view.png"), np.concatenate([L, Rr], 1))
    print(f"\nangle {angle:g} deg  photons {m['photons']:.3g} ({m['frames']} frames, render {m['t_render_loop_s']:.0f}s, {m['device']})")
    print(f"primary: centroid ({cx:.4f}, {cy_:.4f}) mm | EFL*tan = {prim['efl_tan_mm']:.4f} | exact chief ray {xch:.4f} "
          f"({prim['distortion_pct_exact_chief_vs_efl_tan']:+.2f}% vs EFL*tan) | rms {prim['rms_mm'][0]*1e3:.0f}x{prim['rms_mm'][1]*1e3:.0f} um")
    print(f"ghosts: {len(ghosts)}  checks: {json.dumps({k: v for k, v in checks.items() if k != 'photons_by_glossy_depth'})}")
    for g in ghosts:
        q = g.get("pair_nearest")
        print(f"  #{g['rank']:2d} {g['kind']:7s} c=({g['centroid_mm'][0]:7.2f},{g['centroid_mm'][1]:6.2f}) area={g['area_mm2']:7.2f} mm2 bbox={[round(v, 1) for v in g['bbox_mm']]} "
              f"sol={g['solidity']:.2f} E/prim={g['energy_rel_primary']:.1e} on-sensor={g['fraction_area_on_sensor']:.2f}"
              + (f"  nearest pair {q['pair'][0][:3]}|{q['pair'][1][:3]} chief x={q['chief_x_mm']:.3f} d={q['centroid_minus_chief_mm']:+.2f}" if q else ""))
    return checks["pass_primary_within_0p05mm"]

# ----------------------------------------------------------------------------- driver
def get_args(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--angles", type=float, nargs="+", default=[10.0], help="field angles (deg, towards +x); e.g. 0 5 10 15 20")
    p.add_argument("--budget-s", type=float, default=240.0, help="render time budget per angle (s)")
    p.add_argument("--fnum", type=float, default=5.6)
    p.add_argument("--iris-rot-deg", type=float, default=0.0, help="blade-edge-centre angle; 0 puts a mirror axis on +x")
    p.add_argument("--pupil-px", type=int, default=2048, help="photons per frame = pupil-px^2 (1 spp)")
    p.add_argument("--window-mm", type=float, default=0.0, help="pupil-plane window (default: fitted to the photons landing in a 4096 px scout frame)")
    p.add_argument("--mesh-step", type=float, default=0.1, help="radial mesh step of every surface (mm)")
    p.add_argument("--n-phi", type=int, default=1440)
    p.add_argument("--device", default="AUTO", choices=["AUTO", "OPTIX", "CUDA", "CPU"])
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--presc", type=Path, default=ROOT / "research/lens/prescription.json")
    p.add_argument("--out", type=Path, default=ROOT / "research/cycles_gt")
    p.add_argument("--blender", default=BLENDER)
    p.add_argument("--analyse-only", action="store_true")
    a = p.parse_args(argv)
    a.tmp = a.out / "_frame.exr"
    return a

def main():
    if bpy is not None:
        a = get_args(sys.argv[sys.argv.index("--") + 1:])
        a.out.mkdir(parents=True, exist_ok=True)
        return blender_stage(a)
    a = get_args(sys.argv[1:])
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.analyse_only:
        cmd = [a.blender, "-b", "--factory-startup", "--python", str(Path(__file__).resolve()), "--"] + sys.argv[1:]
        if subprocess.run(cmd).returncode:
            sys.exit("Blender stage failed")
    ok = all([analyse(a, ang) for ang in a.angles])
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
