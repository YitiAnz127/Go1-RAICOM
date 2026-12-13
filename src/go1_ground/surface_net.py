"""A geometry-aware residual over the released depth model. Inputs are available on the robot."""
from itertools import chain
import math
import torch
from torch import nn
from .network import TerrainNet


class SurfaceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=TerrainNet()
        self.base.requires_grad_(False)
        self.surface=nn.Sequential(nn.Conv2d(3,20,3,padding=1),nn.SiLU(),
            nn.Conv2d(20,28,3,stride=2,padding=1),nn.SiLU(),
            nn.Conv2d(28,36,3,stride=2,padding=1),nn.SiLU(),nn.Flatten())
        self.correction=nn.Sequential(nn.Linear(36*3*6+2,128),nn.SiLU(),nn.Linear(128,20))
        nn.init.zeros_(self.correction[-1].weight); nn.init.zeros_(self.correction[-1].bias)
        u=(2*(torch.arange(24)+.5)/24-1)*math.tan(math.radians(87/2))
        v=(1-2*(torch.arange(12)+.5)/12)*math.tan(math.radians(58/2))
        v,u=torch.meshgrid(v,u,indexing="ij")
        theta=math.radians(20.)
        self.register_buffer("ray_x",math.cos(theta)+v*math.sin(theta))
        self.register_buffer("ray_y",-u)
        self.register_buffer("ray_z",-math.sin(theta)+v*math.cos(theta))

    def residual_parameters(self):
        return chain(self.surface.parameters(),self.correction.parameters())

    def predict_pair(self,depth,angles):
        valid=(depth>0).float()
        basic=torch.stack((torch.clamp(depth/4.,0,1),valid),dim=1)
        base=self.base.head(torch.cat((self.base.image(basic),angles*4.),dim=1)).reshape(-1,4,5)
        roll,pitch=angles[:,0,None,None],angles[:,1,None,None]
        x=.25228+depth*self.ray_x
        y=-.00050+depth*self.ray_y
        z=.07410+depth*self.ray_z
        h=.32-torch.sin(pitch)*x+torch.cos(pitch)*(torch.sin(roll)*y+torch.cos(roll)*z)
        surface=torch.cat((basic,(valid*h.clamp(-.5,.5)*2).unsqueeze(1)),dim=1)
        delta=self.correction(torch.cat((self.surface(surface),angles*4.),dim=1)).reshape(-1,4,5)
        return torch.sigmoid(base+delta),torch.sigmoid(base)

    def forward(self,depth,angles):
        return self.predict_pair(depth,angles)[0]
