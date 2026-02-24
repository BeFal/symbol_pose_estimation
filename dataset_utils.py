
import os, json, cv2, numpy as np, matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader

import torchvision
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.transforms import functional as F

from pathlib import Path



class my_dataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=False, demo=False):    

        self.img_dir = img_dir
        self.img_files = [str(f) for f in Path(self.img_dir).iterdir() if f.suffix.lower() == ".png"]

        with open(annotations_file, "r") as read_f:
            data = json.load(read_f)
            self.img_labels = data["images"]
            self.ann_labels = data["annotations"]
            self.cat_labels = data["categories"]

        # Need mapping from img filename -> image_annotations, so at the end this loop has to be run over just once
        temp_dict = {}
        for a in self.ann_labels:
            id = a["image_id"]
            if id in temp_dict:
                temp_dict[id].append(a)
            else:
                temp_dict[id] = [a]
        self.map_img_path_2_annotations = {}
        
        for i in self.img_labels:
            filename = i["file_name"]
            img_id = i["id"]
            if not img_id  in temp_dict:
                print(f"Image file {filename} was not annotated. Ignore!")
                continue
            self.map_img_path_2_annotations[filename] = temp_dict[img_id]

        self.transform = transform
        self.demo = demo # Use demo=True if you need transformed and original images (for example, for visualization purposes)


    def __getitem__(self, key):
        img_path = Path(self.img_files[key])
        img_original = cv2.imread(str(img_path))  
        img_original = cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB) 
        img_original = img_original/255.0

        annotations = self.map_img_path_2_annotations[img_path.name]

        # For each object
        bboxes_original = []
        categories = []
        keypoints_original = []
        visibility = []
        cat_dict = {"1":"elevation_kpts", "2":"section_kpts"}
        class_labels = [cat_dict[str(a["category_id"])] for a in annotations]

        for a in annotations: 
            if "keypoints" in a.keys():
                x, y, w, h = a["bbox"]
                x1, y1, x2, y2 = x, y, x+w, y+h

                bboxes_original.append([int(x1), int(y1), int(x2), int(y2)])
                categories.append(a["category_id"])  

                instance_keypoints = []
                for i in range(0, len(a["keypoints"]), 3):
                    x, y, v = a["keypoints"][i:i+3]
                    instance_keypoints.append([x, y, v])

                keypoints_original.append(instance_keypoints)
      

        if self.transform:   
            # Converting keypoints from [x,y,visibility]-format to [x, y]-format + Flattening nested list of keypoints            
            keypoints_original_flattened = [el[0:2] for kp in keypoints_original for el in kp] 
            
            # Apply augmentations
            img_original = img_original.astype(np.float32)
            transformed = self.transform(image=img_original, bboxes=bboxes_original, class_labels=class_labels, keypoints=keypoints_original_flattened)
            img = transformed['image']
            transformed_class_labels = transformed['class_labels']
            bboxes = transformed['bboxes']
            
            # Unflattening list transformed['keypoints']
            # 6 KEYPOINTS IS HARDCODED HERE !
            keypoints_transformed_unflattened = np.reshape(np.array(transformed['keypoints']), (-1,6,2)).tolist() 

            # Converting transformed keypoints from [x, y]-format to [x,y,visibility]-format by appending original visibilities to transformed coordinates of keypoints
            keypoints = []
            for o_idx, obj in enumerate(keypoints_transformed_unflattened): # Iterating over objects
                obj_keypoints = []
                for k_idx, kp in enumerate(obj): # Iterating over keypoints in each object
                    obj_keypoints.append(kp + [keypoints_original[o_idx][k_idx][2]])
                keypoints.append(obj_keypoints)

            #falls keine Annots mehr nach transformation, übermittle original-Annotationen
            if len(bboxes) == 0: 
                img, bboxes, keypoints, transformed_class_labels = img_original, bboxes_original, keypoints_original, class_labels
    
        else:
            img, bboxes, keypoints, transformed_class_labels = img_original, bboxes_original, keypoints_original, class_labels    
            
        
        # Convert everything into a torch tensor    
        target_labels = [int(key) for key, value in cat_dict.items() for item in transformed_class_labels if value == item]
        target_labels = torch.tensor(target_labels, dtype=torch.int64)  #Liste von Cat-IDs für bboxes
        bboxes = torch.tensor(bboxes, dtype=torch.float32)       
        target = {}
        target["boxes"] = bboxes 
        target["labels"] = target_labels
        target["image_id"] = torch.tensor([key])
        target["area"] = (bboxes[:, 3] - bboxes[:, 1]) * (bboxes[:, 2] - bboxes[:, 0])
        target["iscrowd"] = torch.zeros(len(bboxes), dtype=torch.int64)
        target["keypoints"] = torch.tensor(keypoints, dtype=torch.float32)        
        img = np.moveaxis(img, 2, 0)
        img = torch.tensor(img, dtype=torch.float32)
        
        bboxes_original = torch.tensor(bboxes_original, dtype=torch.float32)
        target_original = {}
        target_original["boxes"] = bboxes_original
        categories = torch.tensor(categories)   
        target_original["labels"] = categories 
        target_original["image_id"] = torch.tensor([key])
        target_original["area"] = (bboxes_original[:, 3] - bboxes_original[:, 1]) * (bboxes_original[:, 2] - bboxes_original[:, 0])
        target_original["iscrowd"] = torch.zeros(len(bboxes_original), dtype=torch.int64)
        target_original["keypoints"] = torch.tensor(keypoints_original, dtype=torch.float32)        
        img_original = np.moveaxis(img_original, 2, 0)
        img_original = torch.tensor(img_original, dtype=torch.float32)

        if self.demo:
            return img, target, img_original, target_original
        else:
            return img, target
    
    def __len__(self):
        return len(self.img_files)