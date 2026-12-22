import os, shutil, glob
root = '/home/jarvis/vllm-avx1/vllm'
count = 0
for dirpath, dirnames, filenames in os.walk(root):
    for d in list(dirnames):
        if d == '__pycache__':
            shutil.rmtree(os.path.join(dirpath, d), ignore_errors=True)
            count += 1
print("removed", count, "pycache dirs")