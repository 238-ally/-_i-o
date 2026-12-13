import os,time,statistics
import torch
from torchvision import datasets,transforms
from torch.utils.data import DataLoader

#单次遍历的吞吐量
#ImageFolder属于torch vision中的datasets,专门读取按文件夹分类的图片数据
def measure(workers,prefetch=2,persistent=False):
    dataset=datasets.ImageFolder(
        root="data/train",
        transform=transforms.ToTensor()
    )

#prefetch_factor是提前准备好几批数据
#!!!不是多线程不是多线程
#因为有GIL的存在同一进程同一时刻最多有一个线程执行
#在现在这个场景下,数据读取要进行JPEG解码,这是属于CPU密集而不是io
#多线程并发是cpu计算和数据加载在时间上重叠,而现在的场景是prefetch已经提前准备好都在等待cpu的使用
#persistence_worker在这里本质就是进程池
    loader=DataLoader(
        dataset,       #数据源,告诉DataLoader去哪里读数据
        batch_size=64,
        shuffle=False,
        num_workers=workers,
        prefetch_factor=prefetch if workers>0 else None,  #每个worker提前准备几批数据
        persistent_workers=persistent if workers>0 else False,  #跨epoch使用进程
    )

    t0=time.perf_counter()
    count=0
    for images,labels in loader:
        count+=len(labels)
    elapsed=time.perf_counter()-t0
    return count/elapsed

def measure_epoch(workers,prefetch=2,persistent=True,epoch=3):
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
    for i in range(3):
        for images,labels in loader:
            pass
    elapsed=time.perf_counter()-t0
    return 50000*3/elapsed


if __name__=="__main__":
    for workers in [0,2,4,8]:
        results=[measure(workers) for _ in range(3)]
        print(f"workers={workers}时的平均吞吐量:{statistics.mean(results):.1f}张/秒"
              f"±{statistics.stdev(results):.1f}")

    for prefetch in [1,2,4,8]:
        results=[measure(0,prefetch) for _ in range(3)]
        print(f"固定workers=0,当prefetch_factor={prefetch}时吞吐量为{statistics.mean(results):.1f}张/秒"
             f"±{statistics.stdev(results):.1f}")

    for persistent in [True,False]:
        result=[measure_epoch(4,2,persistent,3) for i in range(3)]
        print(f"固定4进程数,prefetch_factor=2,当persistent={persistent}时吞吐量为{statistics.mean(result):.1f}张/秒"
              f"±{statistics.stdev(result):.1f}")