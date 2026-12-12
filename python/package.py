import glob
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "python", "yolo26vk")


def stage():
    src = os.path.join(ROOT, "bin", "shader")
    dst = os.path.join(PKG, "shader")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if f.endswith(".spv"):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    shutil.copy2(os.path.join(ROOT, "bin", "yolo26.dll"), os.path.join(PKG, "yolo26.dll"))


def unstage():
    shutil.rmtree(os.path.join(PKG, "shader"), ignore_errors=True)
    dll = os.path.join(PKG, "yolo26.dll")
    if os.path.exists(dll):
        os.remove(dll)


def retag():
    dist = os.path.join(ROOT, "dist")
    for whl in glob.glob(os.path.join(dist, "yolo26vk-*-py3-none-any.whl")):
        subprocess.run([sys.executable, "-m", "wheel", "tags",
                        "--platform-tag", "win_amd64", whl], check=True)
        if os.path.exists(whl):
            os.remove(whl)


def main():
    stage()
    try:
        subprocess.run([sys.executable, "-m", "build", "--wheel"], cwd=ROOT, check=True)
        retag()
    finally:
        unstage()
    egg = os.path.join(ROOT, "yolo26vk.egg-info")
    shutil.rmtree(egg, ignore_errors=True)
    for f in sorted(os.listdir(os.path.join(ROOT, "dist"))):
        print(f)


if __name__ == "__main__":
    main()
