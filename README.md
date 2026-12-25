# TriSFNet

## Structure

```
.
├── main_train.py                    # Training script
├── main_test.py                     # Testing script (PSNR / SSIM)
├── models/
│   ├── __init__.py
│   └── network_udncnn.py            # Network architecture
├── utils/
│   ├── __init__.py
│   ├── data_generator.py            # Training patch extraction and dataset
│   └── util.py                      # Inference helpers
├── data/
│   ├── train/                       # BSD400 training images
│   ├── Set12/                       # Set12 test images
│   ├── BSD68/                       # BSD68 test images
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Environment

```bash
pip install -r requirements.txt
```

## Train

```bash
python main_train.py --variant main --sigma 25
```

## Test

```bash
python main_test.py --variant main --sigma 25
```

Public grayscale datasets: BSD400 (training), Set12 and BSD68 (testing).

## License

MIT License.
