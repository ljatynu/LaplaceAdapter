import os
from torchvision import datasets, transforms
from torch.utils.data import Dataset
from dassl.data.datasets import DATASET_REGISTRY, Datum
import torch
from PIL import Image

class Cifar10Dataset(Dataset):
    def __init__(self, cfg, train=True):
        root = os.path.abspath(os.path.expanduser(
            cfg.DATASET.ROOT)) if cfg.DATASET.ROOT else os.path.abspath(os.path.expanduser(os.environ.get("LAPLACE_DATA_ROOT", "data")))
        
        self.data_root = os.path.join(root, 'cifar-10-organized')
        
        self.classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                        'dog', 'frog', 'horse', 'ship', 'truck']
        self.num_classes = len(self.classes)
        
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.data = []
        self.targets = []
        
        for class_name in self.classes:
            class_dir = os.path.join(self.data_root, class_name)
            if not os.path.exists(class_dir):
                print(f"Warning: Class directory not found: {class_dir}")
                continue
            
            label = self.class_to_idx[class_name]
            
            for img_name in sorted(os.listdir(class_dir)):
                if img_name.endswith(('.png', '.jpg', '.jpeg')):
                    if train and not img_name.startswith('test_'):
                        img_path = os.path.join(class_dir, img_name)
                        self.data.append(img_path)
                        self.targets.append(label)
                    elif not train and img_name.startswith('test_'):
                        img_path = os.path.join(class_dir, img_name)
                        self.data.append(img_path)
                        self.targets.append(label)
        
        print(f"Loaded {len(self.data)} {'training' if train else 'test'} samples from {self.data_root}")
        
        self.root = root
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path = self.data[idx]
        label = self.targets[idx]
        
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


@DATASET_REGISTRY.register()
class Cifar10(Dataset):
    def __init__(self, cfg):
        self.dataset_train = Cifar10Dataset(cfg, train=True)
        self.dataset_test = Cifar10Dataset(cfg, train=False)
        
        # The dataset adapter exposes both train_data and test_data.
        class DatasetWrapper:
            def __init__(self, train_dataset, test_dataset):
                self.train_data = train_dataset
                self.test_data = test_dataset
                self.num_classes = train_dataset.num_classes
                self.classes = train_dataset.classes
                self.lab2cname = {i: train_dataset.classes[i] for i in range(train_dataset.num_classes)}
                self.classnames = train_dataset.classes
        
        self.dataset = DatasetWrapper(self.dataset_train, self.dataset_test)

        self.train_x = []
        for idx, (image, label) in enumerate(self.dataset.train_data):
            img_path = self.dataset.train_data.data[idx]
            class_name = self.dataset.train_data.classes[label]
            self.train_x.append(Datum(
                impath=img_path,
                label=label,
                classname=class_name
            ))

        self.test_data = []
        for idx, (image, label) in enumerate(self.dataset.test_data):
            img_path = self.dataset.test_data.data[idx]
            class_name = self.dataset.test_data.classes[label]
            self.test_data.append(Datum(
                impath=img_path,
                label=label,
                classname=class_name
            ))

        self.train_u = None

        self.val_size = 5000
        if self.val_size < len(self.train_x):
            self.train_x, self.val = torch.utils.data.random_split(
                self.train_x,
                [len(self.train_x) - self.val_size, self.val_size]
            )
        else:
            self.val = []

        self.train_data = self.train_x
        self.val_data = self.val
        self.test = self.test_data

        self.num_classes = self.dataset.num_classes
        self.lab2cname = self.dataset.lab2cname
        self.classnames = self.dataset.classnames
        
        print(f"CIFAR-10 dataset initialized:")
        print(f"  - Training samples: {len(self.train_x)}")
        print(f"  - Validation samples: {len(self.val)}")
        print(f"  - Test samples: {len(self.test)}")