# Introduction

angleref_api is a simple unofficial wrapper API for https://angleref.com.

"Angle Ref is a free photo library for artists. Turn the skull on the screen to the angle you want to draw, say a face looking up and to the left, press Search, and it finds real photos of people whose heads sit at that same angle. You can do the same for full-body poses, hands and animals, save the photos you like, and use them as reference while you draw, paint or sculpt."

# Current implementation
Currently, only the head section is supported.
I intend to support pose, animal head & body and hand search in the future.

# How to set up
Clone the repository into your desired path (such as your project's lib directory):
```bash
git clone https://github.com/sean2future/angleref-api.git <destination-path>
```

Set up your virtual envinronment if not already set
```bash
.venv\Scripts\activate   # windows

source .venv/bin/activate # macOS / linux
```

Install the library
```bash
python -m pip install <path-to-library>

python -m pip install . # if you are in the library's root
```

# Quick start
```python
from angleref_api import search, SearchQuery, EulerAngle
from PIL import Image

# searches for heads facing straight at the camera
results = search(SearchQuery(pose=EulerAngle(yaw=0, pitch=0, roll=0)))

# gets the first result's entry and downloads the corresponding image
first = results[0]
image = first.entry.download_image()

# flips the image if the flag is true
if first.flipped:
    image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

# save the image
image.save("head.png")
```

# License
This project is listed under the MIT license.
This project's license does not apply to the provided images.

