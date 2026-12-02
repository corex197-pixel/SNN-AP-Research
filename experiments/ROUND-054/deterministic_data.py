"""Training-source evaluation adapter; same semantics as ROUND-040 EvalTrain."""
from torch.utils.data import Dataset
from PIL import Image
from controlled_data import transform

class EvalTrain(Dataset):
 def __init__(self,ds):self.ds=ds;self.tf=transform(False)
 def __len__(self):return len(self.ds)
 def __getitem__(self,i):return self.tf(Image.fromarray(self.ds.images[i].transpose(1,2,0))),int(self.ds.labels[i]),int(self.ds.ids[i])
