import os,time,statistics
import torch
from torchvision import datasets,transforms
from torch.utils.data import DataLoader

def measure(workers,prefetch=2,persistent=False):
    dataset=datasets.ImageFolder(
        root="data/train",
        transform=transforms.ToTensor()
    )

    loader=DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=workers,
        prefetch_factor=prefetch if workers>0 else None,
        persistent_workers=persistent if workers>0 else False,
    )

    t0=time.perf_counter()
    count=0
    for images,labels in loader:
        count+=len(labels)
    elapsed=time.perf_counter()-t0
    return count/elapsed

if __name__=="__main__":
    for workers in [0,2,4,8]:
        results=[measure(workers) for _ in range(3)]
        print(f"workers={workers}时的平均吞吐量:{statistics.mean(results):.1f}张/秒"
              f"±{statistics.stdev(results):.1f}")