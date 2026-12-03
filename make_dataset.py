import os
import random
import numpy as np
from PIL import Image,ImageDraw

ROOT ="data/train"
NUM_CLASSES=10            
NUM_PER_CLASS=5000
SIZE=224

#np.mgrid[]:生成坐标网络
def make_image(class_idx,img_idx):
    yy,xx=np.mgrid[0:SIZE,0:SIZE]
    base=class_idx*25
    arr=np.stack([
        (xx*225//SIZE+base)%256,
        (yy*255//SIZE+base+60)%256,
        ((xx+yy)*225//(2*SIZE)+base+120)%256,
    ],axis=-1).astype(np.uint8)
    img=Image.fromarray(arr)

#画随机图形
    draw=ImageDraw.Draw(img)
    for _ in range(3):
        x1,y1=random.randint(0,SIZE-60),random.randint(0,SIZE-60)
        x2,y2=x1+random.randint(30,60),y1+random.randint(30,60)
        color=tuple(random.randint(0,255) for _ in range(3))
        draw.rectangle([x1,y1,x2,y2],fill=color)

    draw.text((10,10),f"class{class_idx} #{img_idx}",fill=(255,255,255))
    return img

def main():
    total=0
    for c in range(NUM_CLASSES):
        folder=os.path.join(ROOT,f"class{c}")
        os.makedirs(folder,exist_ok=True)
        for i in range(NUM_PER_CLASS):
            img=make_image(c,i)
            img.save(os.path.join(folder,f"{i:05d}.jpg"),"JPEG",quality=85)
            total+=1
            if total%200==0:
                print(f"已生成{total}张,敬请期待.....")

    size_bytes=sum(
        os.path.getsize(os.path.join(r,f))
        for r,_,fs in os.walk(ROOT) for f in fs
    )
    print(f"完成{total}张,总大小{size_bytes/1024**3:.3f}GB,保存在{ROOT}")

if __name__=="__main__":
    main()