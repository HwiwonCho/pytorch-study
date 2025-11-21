import torch
import numpy as np
from torchviz import make_dot

a=torch.tensor([[1,2,3],[4,5,6]])
make_dot(a)