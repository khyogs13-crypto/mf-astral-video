import os
import shutil

out = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")
here = os.path.dirname(os.path.abspath(__file__))
shutil.copyfile(os.path.join(here, "keyframes.jpg"), out)
print(out)
