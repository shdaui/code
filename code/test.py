import torch
from torch.utils import data
from PIL import Image   #  pip install pillow
import numpy as np
from torchvision import transforms
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import glob
import torchvision
import torch.nn as nn
from sklearn.model_selection import train_test_split
from dataset import Mydataset
from utils import fit
import torch.optim as optim
# from models import NewModel_dense
from Cls_Model import BrainTUmorCls
import pandas as pd
import random
import seaborn as sns
from sklearn.metrics import classification_report,confusion_matrix
from tqdm import tqdm
mpl.use('TkAgg')

image_path = r"E:\data\data\img_test"
def path_list(root):
    image_list = []# 创建一个空的图像列表
    train_image_path = os.path.join(root)# 获取训练图像路径
    # test_image_path = os.path.join(root, 'img_test') # 测试图像路径（被注释掉了）
    path = train_image_path + '/*/*.jpg' # 定义图像路径的通配符
    image_path = glob.glob(train_image_path + '/*/*.jpg')# 获取所有图像的路径
    image_list.extend(image_path) # 将图像路径添加到图像列表中
    # image_path = glob.glob(test_image_path + '/*/*.jpg')# 获取测试图像的路径（被注释掉了）
    image_list.extend(image_path)# 将图像路径添加到图像列表中
    a = len(image_list)# 获取图像列表的长度
    species = os.listdir(train_image_path)# 获取训练图像路径下的所有物种
    all_labels = []# 创建一个空的标签列表
    for img in image_list: # 遍历图像列表
        for i, c in enumerate(species):# 遍历所有物种
            if c in img:# 如果物种在图像路径中
                all_labels.append(i)# 将物种的索引添加到标签列表中

    return image_list, all_labels# 返回图像列表和标签列表

image, label = path_list(image_path)#从image_path中获取图像和标签

# 定义用于验证的图像转换操作
verification_transform = transforms.Compose([
                                            transforms.Resize([224,224]),# 调整图像大小为224x224
                                            transforms.ToTensor(),# 转换为张量
                                            transforms.Normalize(mean=[0.1567,0.1567,0.1567], std=[0.1686,0.1686,0.1686])
                                                ])# 归一化
# 创建用于测试的数据集
test_ds = Mydataset(img_paths=image,labels=label,transform=verification_transform)
test_data = torch.utils.data.DataLoader(test_ds,batch_size=1,shuffle=False)
# 创建一个新的密集模型，有3个输出
model = BrainTUmorCls(in_channel=3,num_class=3)
if torch.cuda.is_available():
    model.to("cuda")
# 加载保存的模型参数
model.load_state_dict(torch.load('./save_file/my_whole_model.pth'))
if torch.cuda.is_available():
    model.to("cuda")
# 初始化测试正确数、测试总数、预测结果和真实标签列表
test_correct = 0
test_total = 0
total_pred = []
tatal_true = []
model.eval()# 将模型设置为评估模式
with torch.no_grad():#上下文管理器，确保在进行推理时不进行梯度计算
    for x, y in tqdm(test_data): # 遍历测试数据
        if torch.cuda.is_available():# 如果GPU可用，则将数据移动到GPU上
            x, y = x.to('cuda'), y.to('cuda')
        y_pred = model(x)# 进行模型推理

        y_pred = torch.argmax(y_pred, dim=1)# 获取预测结果中概率最大的类别
        total_pred.extend(y_pred) # 将预测结果和真实标签添加到总列表中
        tatal_true.extend(y) # 统计预测正确的数量
        test_correct += (y_pred == y).sum().item()
        test_total += y.size(0)# 统计总的样本数量
# 将列表转换为张量
true=torch.tensor(tatal_true)
pred=torch.tensor(total_pred)
true.numpy()# 将张量转换为numpy数组
pred.numpy()
c=confusion_matrix(true,pred)# 计算混淆矩阵
print(c)
# 打印分类报告
result_cl = classification_report(true,pred,digits=4)
print(classification_report(true,pred,digits=4))
# 使用 'w' 模式打开文件 result.txt，指针位于文件开头，如果文件存在则清空文件内容
with open('result.txt','w') as f:
    # 将分类报告结果写入文件
    f.write(result_cl)
# 设置绘图参数
plt.rcParams['font.family'] = 'Times New Roman'# 设置字体
plt.rcParams['font.size'] = 32 # 设置字体大小
figsize = (10,8)# 设置图像大小
# 创建一个新的图像，指定图像大小
plt.figure(1,figsize=figsize)
labels_2 = ['G','M',"P"] # 类别标签
df=pd.DataFrame(c,index=labels_2,columns=labels_2) # 创建数据框
# 创建热力图
heatmap=sns.heatmap(df,annot=True,cmap="Blues",fmt='d')# annot=True 显示数值，cmap="Blues" 设置颜色
# 设置y轴标签旋转方向和位置
heatmap.yaxis.set_ticklabels(heatmap.yaxis.get_ticklabels(), rotation=0, ha='right')
# 设置x轴标签旋转方向和位置
heatmap.xaxis.set_ticklabels(heatmap.xaxis.get_ticklabels(), rotation=0, ha='right')
plt.ylabel('True')# 设置y轴标签
plt.xlabel('Predict')# 设置x轴标签
plt.savefig('result-3064.jpg',dpi=300,format='jpg') # 保存图像为JPEG格式，分辨率300dpi
plt.show()# 显示图像