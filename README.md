# AdvGMM + FAME-Net

使用 Python 3.10。在本目录依次执行：

```sh
python -m pip install torch==2.5.1 -r requirements.txt
python -m fame generate
python -m fame train --samples runs/abu-airport-3/generate/samples.npz
python -m fame evaluate --checkpoint runs/abu-airport-3/train/last.pt
```

检测图保存在 runs/abu-airport-3/evaluate/detection.npy。
