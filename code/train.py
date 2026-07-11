import torch
from torch.utils import data
from PIL import Image   #  pip install pillow
import numpy as np
from torchvision import transforms
import matplotlib.pyplot as plt
import matplotlib as mpl
print(mpl.get_backend())
import os
import glob
import torchvision
import torch.nn as nn
from sklearn.model_selection import train_test_split
from dataset import Mydataset
from utils import fit
import torch.optim as optim
from models import NewModel_dense
import joblib
import pandas as pd
import random
# from models2.Cls_Model import  BrainTUmorCls
from Cls_Model import BrainTUmorCls
mpl.use('TkAgg')

image_path = r"E:\data\data\img_train"

import re  # 引入正则表达式模块



def path_list(root):
    image_list = []# 创建一个空列表来存储图像路径
    train_image_path = os.path.join(root) # 获取训练图像文件夹的路径
    # test_image_path = os.path.join(root, 'img_test') # 获取测试图像文件夹的路径
    path = train_image_path + '/*/*.jpg'# 设置图像路径的通配符
    image_path = glob.glob(train_image_path + '/*/*.jpg')# 获取所有训练图像的文件路径
    image_list.extend(image_path)# 将训练图像路径添加到图像列表中
    # image_path = glob.glob(test_image_path + '/*/*.jpg') # 获取所有测试图像的文件路径
    image_list.extend(image_path)# 将测试图像路径添加到图像列表中
    a = len(image_list)# 获取图像列表的长度
    species = os.listdir(train_image_path)# 获取训练图像文件夹中的类别（物种）
    all_labels = []# 创建一个空列表来存储所有图像的标签
    for img in image_list:# 遍历图像列表中的每个图像路径
        for i, c in enumerate(species):# 遍历每个类别的索引和名称
            if c in img: # 如果类别名称包含在图像路径中
                all_labels.append(i)# 将类别索引添加到所有标签列表中

    return image_list, all_labels # 返回图像列表和对应的标签列表

image, label = path_list(image_path)# 使用path_list函数获取图像路径和标签
# 将数据集划分为训练集和验证集，比例为0.1，随机种子为random_state
train_image_path, val_image_path, train_label, val_label = train_test_split(image,label,test_size=0.1,random_state=random_state)
# 定义训练数据集的图像预处理操作
train_transform = transforms.Compose([
                                transforms.Resize((224,224)),
                                transforms.ToTensor(),
                                transforms.Normalize(mean=[0.1567,0.1567,0.1567], std=[0.1686,0.1686,0.1686]),
                                transforms.RandomRotation(degrees=15),  # 添加随机旋转
                                transforms.RandomHorizontalFlip(p=0.5)  # 添加随机水平翻转
                            ])
# 定义验证数据集的图像预处理操作
verification_transform = transforms.Compose([
                                            transforms.Resize([224,224]),
                                            transforms.ToTensor(),
                                            transforms.Normalize(mean=[0.1567,0.1567,0.1567], std=[0.1686,0.1686,0.1686])
                                                ])
train_ds = Mydataset(img_paths=train_image_path,labels=train_label,transform=train_transform)# 创建训练数据集对象，包括图像路径、标签和预处理操作
val_ds = Mydataset(img_paths=val_image_path,labels=val_label,transform=verification_transform)# 创建验证数据集对象，包括图像路径、标签和预处理操作
#设置模型
model = BrainTUmorCls(in_channel=3,num_class=3)# 创建一个NewModel_dense模型，输入参数为3
if torch.cuda.is_available():
    model.to("cuda")

train_data = torch.utils.data.DataLoader(train_ds,batch_size=16,shuffle=True)# 创建训练数据集的数据加载器，设置批大小为4，打乱数据
val_data = torch.utils.data.DataLoader(val_ds,batch_size=16,shuffle=True)# 创建验证数据集的数据加载器，设置批大小为4，打乱数据

optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001)# 使用Adam优化器，学习率为0.001，仅优化可训练的参数
loss_fn = nn.CrossEntropyLoss()# 定义损失函数为交叉熵损失
# 定义学习率衰减策略为ReduceLROnPlateau，当指标不再提升时降低学习率
exp_lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=0.1,patience=10,verbose=True)
# 初始化训练过程中的损失、准确率等指标列表
train_loss = []
train_acc = []
test_loss = []
test_acc = []
learning_rates = []
best_acc = 0.0
epochs = 100
# 创建一个空的DataFrame用于记录训练过程中的指标
log = pd.DataFrame(index=[], columns=[
    'epoch', 'lr', 'loss', 'acc' , 'val_loss', 'val_acc'
])
early = 0
# 遍历每个epoch进行训练
for epoch in range(epochs):
    print('Epoch [%d/%d]' % (epoch, epochs))

# 调用fit函数进行模型训练，并记录训练过程中的指标
    log_1 = fit (epoch,model,train_data,val_data,optimizer=optimizer,loss_fn=loss_fn,exp_lr_scheduler=exp_lr_scheduler)
    train_loss.append(log_1["loss"])
# 将训练过程中的指标记录到相应的列表中
    train_acc.append(log_1["acc"])
    test_loss.append(log_1["validation_loss"])
    test_acc.append(log_1["validation_acc"])
    learning_rates.append(log_1["lr"])

# 打印当前epoch的训练指标
    print('loss %.4f - acc %.4f - validation_loss %.4f - validation_acc %.4f  - lr %.5f'
          % (log_1['loss'], log_1["acc"], log_1["validation_loss"], log_1["validation_acc"], log_1['lr']))

    # 保存好的模型
    if log_1["validation_acc"] > best_acc:# 如果验证集准确率高于之前记录的最佳准确率
        PATH = './save_file/my_whole_model.pth'  # 保存模型参数到指定路径
        torch.save(model.state_dict(), PATH)
        best_acc = log_1["validation_acc"] # 更新最佳准确率为当前验证集准确率
        early = 0
    early = early+1


    # 保存训练参数
    # 创建一个包含当前epoch训练指标的Series
    tmp = pd.Series([epoch, log_1["lr"], log_1["loss"], log_1["acc"], log_1["validation_loss"], log_1["validation_acc"]
                     ], index=['epoch', 'lr', 'loss', 'acc', 'val_loss', 'val_acc'])
    # 将当前epoch的训练指标记录到log DataFrame中
    log = log.append(tmp, ignore_index=True)
    log.to_csv('./save_file/log.csv', index=False)# 将log DataFrame保存为CSV文件

    if early > 30:
        break
# 创建一个新的图像
np
plt.figure(1)
# 绘制训练集损失值和验证集损失值的变化曲线
plt.plot(range(1, epoch+1+1), train_loss, label='train_loss')
plt.plot(range(1, epoch+1+1), test_loss, label='val_loss')
# 添加图例
plt.legend()
# 将图像保存为JPG文件
plt.savefig("./save_file/loss.jpg", dpi=300)
np
# 创建一个新的图像
plt.figure(2)
# 绘制训练集准确率和验证集准确率的变化曲线
plt.plot(range(1, epoch+1+1), train_acc, label='train_acc')
plt.plot(range(1, epoch+1+1), test_acc, label='test_acc')
# 添加图例
plt.legend()
plt.savefig("./save_file/acc.jpg", dpi=300)# 将图像保存为JPG文件
plt.show()# 显示图像