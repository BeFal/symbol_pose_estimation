
import mlflow

import csv
import os
import random
import sys
import torch
import torchvision
import time


import numpy as np
import albumentations as A 
from pathlib import Path

from torch.utils.data import DataLoader
from torchvision.transforms import functional as F

from utils import collate_fn
import dataset_utils as dataloader
from train_utils import train_one_epoch, val_one_epoch, visualize_training
from test_utils import make_test_pred, coco_evaluate



# Hinweis zu Dataset: 
# -Category-ID muss bei 1 beginnen, 0 ist Background


if __name__ == '__main__':
    
    ################################################
    # PARAMETERS
    ################################################

    NUM_CLASSES = 3 # Classes are: num_classes + 1 for Backgound
    NUM_KEYPOINTS = 6

    EXPERIMENT_NAME = "2508_DSV2_ADAM_32_0.00001"
    EPOCHS = 500
    BATCH_SIZE = 32
    CUDA_GPU = 'cuda:5'
    EARLY_STOP_PATIENCE = 60    # Epochs patience for early stop
    CKPT_INTERVALL = 50         # Epoch-Intervall for saving .pth
    LEARNING_RATE = 0.00001      

    ## FOR DVC-Dokumentation 
    ## This is just for Dokumentation, change in Script manually !
    OPTIMIZER = "ADAM"
    MODEL_ARCHITEKTURE = "kptrcnn_resnet50"
    
    ROOT_DIR = "YOUR_PATH"
    
    ## TRAIN DATA
    TRAIN_IMGS_PATH = ROOT_DIR + "/train/images"
    TRAIN_JSON_PATH = ROOT_DIR + "/train/labels_train.json"
    
    ## AUGMENTATIONS FOR TRAIN
    AUGMENTATIONS = {                   
        'horizontal_flip': True,
        'vertical_flip': True,
        'random_rotate': True,
        'shift_scale_rotate': True,
        'gauss_noise': True,
    }

    ## VALIDATION DATA
    VAL_IMGS_PATH = ROOT_DIR + "/val/images"
    VAL_JSON_PATH = ROOT_DIR + "/val/labels_val.json"

    ## TEST DATA
    TEST_IMGS_PATH = ROOT_DIR + "/test/images"
    TEST_JSON_PATH = ROOT_DIR + "/test/labels_test.json"

    #OKS for Symbols
    OKS_FOR_EM = [0.0000001, 0.0000001, 0.0248, 0.0327, 0.0263, 0.1200]
    OKS_FOR_SM = [0.0130, 0.0139, 0.0134, 0.0123, 0.0156, 0.0581]

    ## Where to store runs
    base_save_path = "./model_runs"
    SAVE_FOLDER = os.path.join(base_save_path, EXPERIMENT_NAME)

    

    ### delete randomness For reproducability during testing -- https://pytorch.org/docs/stable/notes/randomness.html
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    torch.backends.cudnn.benchmark = False

    def seed_worker():
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)
    g = torch.Generator()
    g.manual_seed(42)
    
    
    
        
    
    
    
    
    ###

####################################################################################################################   
    
    if not os.path.exists(SAVE_FOLDER):
        os.mkdir(SAVE_FOLDER)

    device = torch.device(CUDA_GPU) if torch.cuda.is_available() else torch.device('cpu')
    print(f"Running on device {device}!")


    ## AUGMENTATIONS 
    def train_transform(horizontal_flip=True, vertical_flip=True, random_rotate=True, shift_scale_rotate=True, gauss_noise=True):
        transforms = [
            A.HorizontalFlip(p=0.5) if horizontal_flip else A.NoOp(),
            A.VerticalFlip(p=0.5) if vertical_flip else A.NoOp(),
            A.RandomRotate90(p=0.5) if random_rotate else A.NoOp(),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=20, p=0.5) if shift_scale_rotate else A.NoOp(),
            A.GaussNoise(var_limit=0.2, p=0.5) if gauss_noise else A.NoOp(),
        ]
        return A.Compose(transforms, keypoint_params=A.KeypointParams(format='xy', remove_invisible=False), bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels']))


    ## DATASETS 
    # dataset_train = dataloader.my_dataset(TRAIN_JSON_PATH, TRAIN_IMGS_PATH, transform=train_transform(**AUGMENTATIONS), demo=False)
    # dataloader_train = DataLoader(dataset_train, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    ## No randomness:
    dataset_train = dataloader.my_dataset(TRAIN_JSON_PATH, TRAIN_IMGS_PATH, transform=train_transform(**AUGMENTATIONS), demo=False)
    dataloader_train = DataLoader(dataset_train, batch_size=BATCH_SIZE, collate_fn=collate_fn, worker_init_fn=seed_worker, generator=g)

    # dataset_val = dataloader.my_dataset(VAL_JSON_PATH, VAL_IMGS_PATH, demo=False)
    # dataloader_val = DataLoader(dataset_val, batch_size=BATCH_SIZE, shuffle=True, collate_fn=utils.collate_fn)
    ## No randomness:
    dataset_val = dataloader.my_dataset(VAL_JSON_PATH, VAL_IMGS_PATH, demo=False)
    dataloader_val = DataLoader(dataset_val, batch_size=BATCH_SIZE, collate_fn=collate_fn, worker_init_fn=seed_worker, generator=g)


    ## CREATE MODEL
    ## trainable_backbone_layers - default is 3
    ## The input to the model is expected to be a list of tensors, each of shape [C, H, W]... Different images can have different sizes.
    ## Max-size kpt_rcnn takes is 1333
    model = torchvision.models.detection.keypointrcnn_resnet50_fpn(
                                                        weights_backbone=torchvision.models.ResNet50_Weights.DEFAULT,
                                                        num_keypoints=NUM_KEYPOINTS,
                                                        num_classes=NUM_CLASSES)      
    model.to(device)


    ## OPTIMIZER
    #optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=0.0005, nesterov=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    #lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.3) 
    print("Ready")


    ## INIT CSV-WRITER
    csv_file = open(os.path.join(SAVE_FOLDER, "losses.csv"), mode="w", newline="")
    csv_path = os.path.join(SAVE_FOLDER, "losses.csv")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["Mode", "Epoch", "Loss", "Loss Classifier", "loss_box_reg", "loss_keypoint", "loss_objectness", "loss_rpn_box_reg", \
                         "elev_bbox_ap", "elev_bbox_ar", "elev_kpt_ap", "elev_kpt_ar", "sect_bbox_ap", "sect_bbox_ar", "sect_kpt_ap", "sect_kpt_ar"])


    ## TRAINING
    #########################################################################################################
    data_logging = []
    best_validation_loss = float('inf')
    current_patience = 0
    best_val_mAP = -1 


    ## parameters
    params = {
        "name" : EXPERIMENT_NAME, 
        "model" : MODEL_ARCHITEKTURE,
        "epochs" : EPOCHS,
        "batch_size" : BATCH_SIZE, 
        "Early_stop_patience" : EARLY_STOP_PATIENCE, 
        "GPU" : CUDA_GPU, 
        "optimizer" : OPTIMIZER,
        "initial_lr" : LEARNING_RATE,
        "augmentations": AUGMENTATIONS,
        "OKS_FOR_EM" : OKS_FOR_EM, 
        "OKS_FOR_SM" : OKS_FOR_SM 
    }
    
    
    with mlflow.start_run():
        mlflow.log_param("lr", LEARNING_RATE)
        mlflow.log_param("Optimizer", OPTIMIZER)
        mlflow.log_param("model", MODEL_ARCHITEKTURE)
        mlflow.log_param("BATCH_SIZE", BATCH_SIZE)
        
        mlflow.log_param("Early_stop_patience", EARLY_STOP_PATIENCE)
        
        # Your ml code

        for e in range(EPOCHS):

            ## Train
            model, train_loss = train_one_epoch(model, dataloader_train, device, 
                                                optimizer, csv_writer, e)
            
            mlflow.log_metric(key="train_loss", value=train_loss, step=e, timestamp=time.time())

            ## Validation
            val_loss, elev_bbox_ap, elev_kpt_ap, sect_bbox_ap, sect_kpt_ap = val_one_epoch(model, dataloader_val, device, 
                                                                                        csv_writer, OKS_FOR_EM, OKS_FOR_SM, CUDA_GPU, 
                                                                                        VAL_IMGS_PATH, VAL_JSON_PATH, 
                                                                                        SAVE_FOLDER, e)

            mlflow.log_metric(key="val_loss", value=val_loss, step=e, timestamp=time.time())
            mlflow.log_metric(key="elev_bbox_ap", value=elev_bbox_ap, step=e, timestamp=time.time())
            mlflow.log_metric(key="elev_kpt_ap", value=elev_kpt_ap, step=e, timestamp=time.time())
            mlflow.log_metric(key="sect_bbox_ap", value=sect_bbox_ap, step=e, timestamp=time.time())
            mlflow.log_metric(key="sect_kpt_ap", value=sect_kpt_ap, step=e, timestamp=time.time())
            
            
            ## best Model mAP-wise
            if (elev_bbox_ap + elev_kpt_ap + sect_bbox_ap + sect_kpt_ap) > best_val_mAP: 
                best_val_mAP = (elev_bbox_ap + elev_kpt_ap + sect_bbox_ap + sect_kpt_ap)
                best_model = model
                best_model_name = f"best_model_ep_{e}.pth"

            ## Checkpoint saving
            if e % CKPT_INTERVALL == 0: 
                torch.save(model, os.path.join(SAVE_FOLDER, f"keypoint-rcnn_{e}.pth"))

            ## Early-stop-stuff
            if val_loss < best_validation_loss:
                best_validation_loss = val_loss
                current_patience = 0
            else:
                current_patience += 1
            if current_patience >= EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {e} due to lack of improvement in validation loss.")
                break
 

    ## Visualize trainig & DVC log Images of Train-Loss and Val-MAP 
    visualize_training(csv_path, SAVE_FOLDER)

    csv_file.close()

    #save params as .txt
    params_file_path = os.path.join(SAVE_FOLDER, 'params.txt')
    with open(params_file_path, 'w') as file:
        for key, value in params.items():
            file.write(f"{key}: {value}\n")

    #Save final Models
    torch.save(model, os.path.join(SAVE_FOLDER, f"final_model.pth"))
    torch.save(best_model, os.path.join(SAVE_FOLDER, best_model_name))



    #TEST FINAL MODEL ON TEST DATA
    #########################################################################################################
    TEST_SCORE_THRES = 0.01            # As in coco-paper, leave this way, higher score only for visualisation
    predictions = make_test_pred(TEST_SCORE_THRES, CUDA_GPU, TEST_IMGS_PATH, TEST_JSON_PATH, best_model, SAVE_FOLDER, "full")

    test_output = os.path.join(SAVE_FOLDER, f"test_results.txt")
    with open(test_output, "w") as test_output_file:

        sys.stdout = test_output_file

        print("BBOX & KPTS for ELEVATION-SYMBOL")
        elev_bbox_ap, elev_bbox_ar = coco_evaluate(predictions, TEST_JSON_PATH, OKS_FOR_EM, "bbox", [1])
        elev_kpt_ap, elev_kpt_ar = coco_evaluate(predictions, TEST_JSON_PATH, OKS_FOR_EM, "keypoints", [1])
        print("---------------------------------------------------------------------------------------------")
        print("BBOX & KPTS for SECTION-SYMBOL")
        sect_bbox_ap, sect_bbox_ar = coco_evaluate(predictions, TEST_JSON_PATH, OKS_FOR_SM, "bbox", [2])
        sect_kpt_ap, sect_kpt_ar = coco_evaluate(predictions, TEST_JSON_PATH, OKS_FOR_SM, "keypoints", [2])


    


