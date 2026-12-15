"""Check the camera framing hint in research/hdri/hdri_stats.json: render the recommended HDRI with the suggested
Euler angles (50 mm, 36 mm sensor) and report where the sun lands in the frame (expect x~0.50, y~0.33 from the top).
Run: blender -b --factory-startup --python research/tools/hdri_camera_check.py"""
import bpy, json, math, os, tempfile
import numpy as np

root = os.getcwd()   # run from the repo root
d = json.load(open(os.path.join(root, "research/hdri/hdri_stats.json")))
rec = d["recommendation"]
sc = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
sc.render.engine = "CYCLES"; sc.cycles.samples = 4; sc.cycles.device = "CPU"; sc.cycles.use_denoising = False
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 300, 200, 100
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.image_settings.color_depth = "32"
img = bpy.data.images.load(os.path.join(root, rec["file"]))
img.colorspace_settings.name = "Non-Color"
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
nt = w.node_tree
env = nt.nodes.new("ShaderNodeTexEnvironment"); env.image = img
bg = [n for n in nt.nodes if n.type == "BACKGROUND"][0]
nt.links.new(env.outputs["Color"], bg.inputs["Color"])
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.lens = 50; cam.data.sensor_width = 36
cam.rotation_euler = [math.radians(a) for a in rec["camera_framing_50mm_ff"]["rotation_euler_deg"]]
sc.render.filepath = os.path.join(tempfile.mkdtemp(), "v.exr")
bpy.ops.render.render(write_still=True)
im = bpy.data.images.load(sc.render.filepath); im.colorspace_settings.name = "Non-Color"
a = np.empty(300 * 200 * im.channels, np.float32); im.pixels.foreach_get(a)
a = a.reshape(200, 300, im.channels)[::-1, :, :3]                      # row 0 = top
Y = a @ np.array([0.2126, 0.7152, 0.0722])
y, x = np.unravel_index(np.argmax(Y), Y.shape)
print("SUNPOS x=%.3f y_from_top=%.3f peak=%.3g (expect x~0.50, y~0.33)" % ((x + .5) / 300, (y + .5) / 200, Y.max()))
