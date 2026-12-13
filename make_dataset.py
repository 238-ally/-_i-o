import os   #操作系统接口:路径拼接,建目录,取文件大小哦啊,遍历目录
import random  #生成随机数
import numpy as np #数组计算:生成坐标网络,拼像素矩阵
from PIL import Image,ImageDraw  #图像处理:Image建图存图,ImageDraw在图画中写字画画

#确定数据根目录,10个类别,每个类别5000张图片,像素224*224
ROOT ="data/train"
NUM_CLASSES=10            
NUM_PER_CLASS=5000
SIZE=224

#np.mgrid[]:生成坐标网络
#0:size表示坐标从0~SIZE-1
#.astype(np.unit8)表示转成8位无符号整数
#Image.fromarray()表示把numpy数组转成PIL Image对象,这样接下来才能用PIL画图
def make_image(class_idx,img_idx):
    yy,xx=np.mgrid[0:SIZE,0:SIZE]
    base=class_idx*25    #每个类别有一个色偏移
    arr=np.stack([
        (xx*225//SIZE+base)%256,     #按列渐变
        (yy*255//SIZE+base+60)%256,   #按行渐变
        ((xx+yy)*225//(2*SIZE)+base+120)%256, #按行列渐变
    ],axis=-1).astype(np.uint8)
    img=Image.fromarray(arr)

#画随机图形
    draw=ImageDraw.Draw(img)   #创建画图对象,可以在img上画图写字
    for _ in range(3):
        x1,y1=random.randint(0,SIZE-60),random.randint(0,SIZE-60)
        x2,y2=x1+random.randint(30,60),y1+random.randint(30,60)
        color=tuple(random.randint(0,255) for _ in range(3))
        draw.rectangle([x1,y1,x2,y2],fill=color)

    draw.text((10,10),f"class{class_idx} #{img_idx}",fill=(255,255,255))
    return img


#os.path.join把路径和文件名称拼接在一起
#os.makedies在磁盘上创建目录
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