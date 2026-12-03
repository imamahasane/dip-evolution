import cv2
from skimage import data, img_as_float

from common import add_gauss, camera, save_img


def main():
    x = camera()
    blur = cv2.GaussianBlur(x, (0, 0), 2.5)          # A: optical blur
    save_img("pipe_x", x)
    save_img("pipe_Ax", blur)
    save_img("pipe_y", add_gauss(blur, 20, seed=9))  # y = Ax + n
    save_img("app_retina", img_as_float(data.retina())[60:-60, 60:-60])
    save_img("app_hubble", img_as_float(data.hubble_deep_field()))
    save_img("app_ihc", img_as_float(data.immunohistochemistry()))
    save_img("app_motorcycle", img_as_float(data.stereo_motorcycle()[0]))
    save_img("app_page", img_as_float(data.page()))
    print("ok")


if __name__ == "__main__":
    main()
