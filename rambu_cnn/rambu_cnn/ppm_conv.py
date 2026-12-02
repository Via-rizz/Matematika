from PIL import Image

img = Image.open("data\GTSRB\Final_Training\Images\00000\00000_00000.ppm")

print(img.format, img.size, img.mode)

img.save("hasil.png")
img.save("hasil.jpg", quality=95)
