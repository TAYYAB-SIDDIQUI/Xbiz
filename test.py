import requests
import os

all_images=os.listdir("images")
def testimg(image):
        fn = f"images/{image}"
        print(image)

        with open(fn, "rb") as f:

            r = requests.post("http://127.0.0.1:5000/upload", files={"file": f})

            print(r.status_code)

            print(r.text)
for i in all_images:
    testimg(i)