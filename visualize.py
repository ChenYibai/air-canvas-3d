from vispy import app, scene
import numpy as np

canvas = scene.SceneCanvas(keys='interactive', show=True)
view = canvas.central_widget.add_view()
view.camera = 'turntable'

TRIM_TIME = 0.33 # in seconds
with open('trajectory.txt', 'r') as f:
    points = [(0,0,0)]
    last_t = -100.
    for line in f:
        x, y, z, t = map(float, line.split())
        if t - last_t > TRIM_TIME:
            points = points[:-1]
            points.append((x, y, z))
        else:
            points.append((x, y, z))
            points.append((x, y, z))
        last_t = t
points = np.array(points[:-1])

lines = scene.visuals.Line(
    pos=points,
    connect='segments',
    width=2,
    color='red'
)
view.add(lines)
axes = scene.visuals.XYZAxis(parent=view.scene)
view.add(axes)
app.run()
