from ultralytics.utils import ASSETS

from app.pipeline import Analytics, Detector, Settings, cv2

c = Settings(heat=0.6, density=True)
d = Detector(c)
s = Analytics()
for _ in range(3):
    _, data = d.process(cv2.imread(str(ASSETS / "bus.jpg")), c, s)
    print(data)
    assert data["current"] > 0
