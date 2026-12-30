# GUP

Reference implementation of GUP for social session-based recommendation with generative user profile-assisted denoising.

## Model Framework

![GUP model framework](assets/gup-framework.png)

## Requirements

- python 3.9.13
- torch 1.10.1+cu111
- dgl-cuda10.2 0.9.1post1
- numpy 1.21.5
- pandas 1.4.4
- faiss-gpu 1.7.3
- CUDA 12.0

Profile generation additionally requires requests, sentence-transformers and a local 768-dimensional text encoder.

## Train and Evaluate

Download the Yelp dataset from Releases and extract it into the project directory.

Run the following command from the project directory:

```bash
python run.py --model GUP --dataset-dir datasets/yelp --augment-type reorder --num-workers 0 --device 0
```

Change `--dataset-dir` for other datasets. Use `--device -1` for CPU. Training reads `user_profile_emb.pkl` from the dataset directory by default; generate it with `preprocess/generate_user_profile.py` using your own service and text encoder configuration.

## Acknowledgment

The training/data pipeline builds on [SEFrame](https://github.com/twchen/SEFrame).
