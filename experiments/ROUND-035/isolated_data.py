"""Isolated data access helpers; kernel policy is mandatory for formal use."""
import random
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from controlled_data import transform
class IsolatedDataset(Dataset):
 def __init__(self,path,training):
  with np.load(path,allow_pickle=False) as data:
   self.images=data['images'];self.labels=data['labels'];self.ids=data['ids']
  self.transform=transform(training)
 def __len__(self):return len(self.ids)
 def __getitem__(self,i):
  return self.transform(Image.fromarray(self.images[i].transpose(1,2,0))),int(self.labels[i]),int(self.ids[i])
