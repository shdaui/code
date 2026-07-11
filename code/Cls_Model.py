import torch
from torch import nn
from ResCA import CA_Block
from ASPP import ASPP
class Conv(nn.Module):
    def __init__(self,in_channel,out_channel,k_size,stride):
        super(Conv, self).__init__()
        self.conv = nn.Conv2d(in_channels=in_channel,out_channels=out_channel,kernel_size=k_size,stride=stride,padding=k_size//2)
        self.bn = nn.BatchNorm2d(out_channel)
        self.act = nn.ReLU()

    def forward(self,x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x
class Depwise(nn.Module):
    def __init__(self,in_channel):
        super(Depwise, self).__init__()
        self.depthwise = nn.Conv2d(in_channels=in_channel,out_channels=in_channel,kernel_size=3,stride=1,padding=1,groups=in_channel)
        # self.pointwise = nn.Conv2d(in_channels=in_channel,out_channels=in_channel,kernel_size=3,stride=1,padding=1,gr)
        self.bn = nn.BatchNorm2d(in_channel)
        self.act = nn.ReLU()
    def forward(self,x):
        x = self.depthwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class Downsample(nn.Module):
    def __init__(self,in_channel):
        super(Downsample, self).__init__()
        self.conv1 = Conv(in_channel=in_channel,out_channel=in_channel,k_size=3,stride=2)
        self.maxpool = nn.MaxPool2d(2)
        self.conv2 = Conv(in_channel= in_channel*2,out_channel=in_channel,k_size=1,stride=1)
    def forward(self,x):
        x1 = self.conv1(x)
        x2 = self.maxpool(x)
        x = torch.cat([x1,x2],dim=1)
        x = self.conv2(x)
        return x

class Back(nn.Module):
    def __init__(self,in_channel,out_channel,short_cut):
        super(Back, self).__init__()
        hide_channel = in_channel*2
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.conv1 = nn.Sequential(
                                    Conv(in_channel=in_channel,out_channel=hide_channel,k_size=1,stride=1),
                                    Depwise(in_channel=hide_channel)
                                        )
        self.att = CA_Block(channel=hide_channel,reduction=16)

        self.conv2 = Conv(in_channel=hide_channel,out_channel=out_channel,k_size=1,stride=1)
        self.short_cut = short_cut
    def forward(self,x):
        x1 = self.conv1(x)
        x1 = self.att(x1)
        x1 = self.conv2(x1)

        if self.short_cut and self.in_channel == self.out_channel:
            return x+x1
        else:
            return x1

class BrainTUmorCls(nn.Module):
    def __init__(self,in_channel,num_class):
        super(BrainTUmorCls, self).__init__()
        middel = 32
        self.conv0 = nn.Sequential(
            Conv(in_channel=in_channel,out_channel=middel//2,k_size=5,stride=1),
            Conv(in_channel=middel//2,out_channel=middel,k_size=5,stride=1)
        )
        self.down0 = Downsample(in_channel=middel)

        self.back1 = Back(in_channel=middel,out_channel=middel*2,short_cut=True)
        self.down1 = Downsample(in_channel=middel*2)

        self.back2 = nn.Sequential(
                                    Back(in_channel=middel*2,out_channel=middel*2,short_cut=True),
                                    Conv(in_channel=middel*2,out_channel=middel*2*2,k_size=3,stride=1),
                                    Downsample(in_channel=middel*2*2)
                                    )

        self.back3 = nn.Sequential(
                                     Back(in_channel=middel*2*2,out_channel=middel*2*2,short_cut=True),
                                     Conv(in_channel=middel*2*2,out_channel=middel*2*2*2,k_size=3,stride=1),
                                     Downsample(in_channel=middel*2*2*2)
                                         )

        self.back4 = nn.Sequential(
                                    Back(in_channel=middel * 2 * 2 * 2, out_channel=middel * 2 * 2 * 2, short_cut=True),
                                    Conv(in_channel=middel * 2 * 2 * 2, out_channel=middel * 2 * 2 * 2 * 2, k_size=3, stride=1),
                                    Downsample(in_channel=middel * 2 * 2 * 2 * 2)
                                    )
        self.aspp = ASPP(in_channel=middel * 2 * 2 * 2 * 2)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.cls = nn.Linear(in_features=middel * 2 * 2 * 2 * 2,out_features=3)

    def forward(self,x):
        x = self.conv0(x)
        x = self.down0(x)
        x = self.back1(x)
        x = self.down1(x)

        x = self.back2(x)
        x = self.back3(x)
        x = self.back4(x)
        x = self.aspp(x)
        x = self.avg(x)
        x = torch.flatten(x,1)
        x = self.cls(x)
        return x

if __name__ == "__main__":
    x = torch.randn(2,4,224,224)
    net = BrainTUmorCls(in_channel=4,num_class=3)
    out = net(x)
    print(out.size())