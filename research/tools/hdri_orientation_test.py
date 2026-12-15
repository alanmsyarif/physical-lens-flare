"""Empirically verify how Cycles maps an equirectangular image onto world directions (Blender 5.x).

Run: blender -b --factory-startup --python research/tools/hdri_orientation_test.py -- OUT.json
Builds a 64x32 float image with colour patches at known (u,v), renders 6 tiny views from the origin along
+X,-X,+Y,-Y,+Z,-Z (world = that image, 'Standard' view transform, no objects) and reports which patch each axis sees.
"""
import bpy, json, math, os, sys, tempfile
import numpy as np

out_json = sys.argv[sys.argv.index("--") + 1]
W, H = 64, 32
img = bpy.data.images.new("t", W, H, float_buffer=True)
a = np.full((H, W, 4), 0.02, np.float32); a[..., 3] = 1
def patch(u, v, rgb, r=3):
    cx, cy = int(u * W), int(v * H)          # row 0 = bottom => v measured from bottom
    a[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1, :3] = rgb
patch(0.5, 0.5, (0, 1, 0))      # green  : image centre
patch(0.25, 0.5, (1, 0, 0))     # red    : u = 0.25
patch(0.75, 0.5, (0, 0, 1))     # blue   : u = 0.75
patch(0.02, 0.5, (1, 1, 1))     # white  : u ~ 0 (wraps to the seam)
a[-3:, :, :3] = (1, 1, 0)       # yellow : top 3 rows (+Z pole; row index H-1 = top)
a[:3, :, :3] = (0, 1, 1)        # cyan   : bottom 3 rows (-Z pole)
img.pixels.foreach_set(a.ravel()); img.update()

sc = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)   # factory scene has a cube around the origin
sc.render.engine = "CYCLES"
sc.cycles.samples = 4; sc.cycles.device = "CPU"
sc.cycles.use_denoising = False
sc.render.resolution_x = sc.render.resolution_y = 16
sc.render.resolution_percentage = 100
sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
sc.render.image_settings.file_format = "OPEN_EXR"
w = bpy.data.worlds.new("w"); sc.world = w
w.use_nodes = True
nt = w.node_tree; nt.nodes.clear()
env = nt.nodes.new("ShaderNodeTexEnvironment"); env.image = img; env.interpolation = "Closest"
bg = nt.nodes.new("ShaderNodeBackground"); outn = nt.nodes.new("ShaderNodeOutputWorld")
nt.links.new(env.outputs["Color"], bg.inputs["Color"]); nt.links.new(bg.outputs["Background"], outn.inputs["Surface"])
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.lens = 20
views = {"+X": (90, 0, -90), "-X": (90, 0, 90), "+Y": (90, 0, 0), "-Y": (90, 0, 180), "+Z": (180, 0, 0), "-Z": (0, 0, 0)}  # camera looks down its local -Z
names = {(0, 1, 0): "green(u=.5,v=.5)", (1, 0, 0): "red(u=.25)", (0, 0, 1): "blue(u=.75)", (1, 1, 1): "white(u~0/1 seam)",
         (1, 1, 0): "yellow(top row)", (0, 1, 1): "cyan(bottom row)"}
res = {}
tmp = tempfile.mkdtemp()
for k, (rx, ry, rz) in views.items():
    cam.rotation_euler = tuple(math.radians(x) for x in (rx, ry, rz))
    p = os.path.join(tmp, "v.exr")
    sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(p, check_existing=False)
    buf = np.empty(16 * 16 * 4, np.float32); im.pixels.foreach_get(buf)
    px = buf.reshape(16, 16, 4)[8, 8, :3]
    rgb = tuple(int(round(float(x))) if x > 0.5 else 0 for x in px)
    res[k] = dict(rgb=[round(float(x), 3) for x in px], sees=names.get(rgb, "background/other"))
    bpy.data.images.remove(im)
json.dump(res, open(out_json, "w"), indent=1)
print("ORIENT", json.dumps(res))
