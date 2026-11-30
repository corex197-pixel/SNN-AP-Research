"""Application-level train-only loader; kernel confinement remains mandatory."""
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from controlled_data import transform
ROOT=Path(__file__).resolve().parents[2]
TRAIN=ROOT/'experiments/EXP-035/data/train.npz'
class TrainDataset(Dataset):
 def __init__(self):
  with np.load(TRAIN,allow_pickle=False) as data:
   self.images=data['images'];self.labels=data['labels'];self.ids=data['ids']
  assert len(self.ids)==45000
  self.transform=transform(True)
 def __len__(self):return len(self.ids)
 def __getitem__(self,i):return self.transform(Image.fromarray(self.images[i].transpose(1,2,0))),int(self.labels[i]),int(self.ids[i])
