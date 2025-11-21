import torch
import numpy as np
from torchviz import make_dot
from IPython.display import display

x=torch.tensor([1.],requires_grad=True)
y=x**2
y.retain_grad()
z=3*y
z.backward()
print(x.grad)
print(y.grad)
a=make_dot(z)
display(a)