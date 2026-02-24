import numpy as np, matplotlib.pyplot as plt
import  os, cv2, torch, sys, torchvision, json, csv
from pathlib import Path
from tqdm import tqdm

from test_utils import make_test_pred, coco_evaluate



###########################
## Function for Training ##
###########################
def train_one_epoch(model, dataloader, device, optimizer, csv_writer, e): 
    model.train()
    total_train_loss = 0.0 

    for i, data in enumerate(dataloader):
        inputs, labels = data
        optimizer.zero_grad()

        images = list(image.to(device) for image in inputs)
        targets = [{k: v.to(device) for k, v in t.items()} for t in labels]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        print("Epoch:", e, "Iteration:", i, "Losses: ", losses.item(), "loss_box_reg: ", loss_dict['loss_box_reg'].item(), "loss_keypoint: ", loss_dict['loss_keypoint'].item())
        csv_writer.writerow(["train", e, losses.item(), loss_dict['loss_classifier'].item(), loss_dict['loss_box_reg'].item(), loss_dict['loss_keypoint'].item(), loss_dict['loss_objectness'].item(), loss_dict['loss_rpn_box_reg'].item(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        losses.backward()
        optimizer.step() 
        #lr_scheduler.step()

        total_train_loss += losses.item()

    total_train_loss += total_train_loss/len(dataloader)
    return model, total_train_loss



#############################
## Function for Validation ##
#############################
def val_one_epoch(model, dataloader, device, csv_writer, OKS_FOR_EM, OKS_FOR_SM, CUDA_GPU, VAL_IMGS_PATH, VAL_JSON_PATH, SAVE_FOLDER, e): 
    ## model.eval() geht nicht weil pytorch doof: https://stackoverflow.com/questions/60339336/validation-loss-for-pytorch-faster-rcnn - gibt auch noch mehr issues dazu
    ## val_pred = model(images, targets) #Hier kommen die Predictions raus
    model.train()
    total_val_loss = 0.0 
    val_score_threshold = 0.01 #as in coco paper

    with torch.no_grad():
        for i, data in enumerate(dataloader):
            inputs, labels = data

            images = list(image.to(device) for image in inputs)
            targets = [{k: v.to(device) for k, v in t.items()} for t in labels]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            print("Val_Epoch:", e, "Iteration:", i, "Losses: ", losses.item(), "loss_box_reg: ", loss_dict['loss_box_reg'].item(), "loss_keypoint: ", loss_dict['loss_keypoint'].item())
            csv_writer.writerow(["val", e, losses.item(), loss_dict['loss_classifier'].item(), loss_dict['loss_box_reg'].item(), loss_dict['loss_keypoint'].item(), loss_dict['loss_objectness'].item(), loss_dict['loss_rpn_box_reg'].item(), 0.0, 0.0, 0.0, 0.0])

            total_val_loss += losses.item()

    ## val-coco-Evaluate mAP: Code in: _coco_eval.py
    val_pred_path = make_test_pred(val_score_threshold, CUDA_GPU, VAL_IMGS_PATH, VAL_JSON_PATH, model, SAVE_FOLDER, "val")
    elev_bbox_ap, elev_bbox_ar = coco_evaluate(val_pred_path, VAL_JSON_PATH, OKS_FOR_EM, "bbox", [1])
    elev_kpt_ap, elev_kpt_ar = coco_evaluate(val_pred_path, VAL_JSON_PATH, OKS_FOR_EM, "keypoints", [1])
    sect_bbox_ap, sect_bbox_ar = coco_evaluate(val_pred_path, VAL_JSON_PATH, OKS_FOR_SM, "bbox", [2])
    sect_kpt_ap, sect_kpt_ar = coco_evaluate(val_pred_path, VAL_JSON_PATH, OKS_FOR_SM, "keypoints", [2])

    print("elev_bbox_ap:", elev_bbox_ap, "elev_bbox_ar:", elev_bbox_ar, "elev_kpt_ap:", elev_kpt_ap, "elev_kpt_ar:", elev_kpt_ar)
    print("sect_bbox_ap:", sect_bbox_ap, "sect_bbox_ar:", sect_bbox_ar, "sect_kpt_ap:", sect_kpt_ap, "sect_kpt_ar:", sect_kpt_ar)
    csv_writer.writerow(["val_mAP", e, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, elev_bbox_ap, elev_bbox_ar, elev_kpt_ap, elev_kpt_ar, sect_bbox_ap, sect_bbox_ar, sect_kpt_ap, sect_kpt_ar])
        
    ## make val-loss & return
    total_val_loss += total_val_loss/len(dataloader)
    return total_val_loss, elev_bbox_ap, elev_kpt_ap, sect_bbox_ap, sect_kpt_ap, 



###########################
## Visualize Loss-Kurves ##
###########################
def visualize_training(csv_path, SAVE_FOLDER):

    with open(csv_path, 'r') as csvfile:
        csv_reader = csv.DictReader(csvfile)
        data = list(csv_reader)

    train_losses = [float(row['Loss']) for row in data if row['Mode'] == 'train']
    val_losses = [float(row['Loss']) for row in data if row['Mode'] == 'val']
    train_iterations = list(range(len(train_losses)))
    val_iterations = np.linspace(0, len(train_losses)-1, len(val_losses))

    ## Plot for "train" and "val" Losses
    plt.figure(figsize=(10, 6))
    plt.plot(train_iterations, train_losses, label='Train Loss')
    plt.plot(val_iterations, val_losses, label='Validation Loss')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.title('Train and Validation Losses')
    plt.legend()
    plt.savefig(os.path.join(SAVE_FOLDER, 'train_val_losses.png'))
    plt.close()

    ## Plot for mAP Class 1
    plt.figure(figsize=(10, 6))
    bbox_ap_5_95 = [float(row['elev_bbox_ap']) for row in data if row['Mode'] == 'val_mAP']
    kpt_ap_5_95 = [float(row['elev_kpt_ap']) for row in data if row['Mode'] == 'val_mAP']
    epochs = list(range(len(bbox_ap_5_95)))
    plt.plot(epochs, bbox_ap_5_95, label='EM_bbox_ap_5_95')
    plt.plot(epochs, kpt_ap_5_95, label='EM_kpt_ap_5_95')
    plt.xlabel('Epochs')
    plt.ylabel('Average Precision (AP)')
    plt.title('Validation mAP Metrics')
    plt.legend()
    plt.savefig(os.path.join(SAVE_FOLDER,'ES_train_mAP_losses.png'))
    plt.close()

    ## Plot for mAP
    plt.figure(figsize=(10, 6))
    bbox_ap_5_95 = [float(row['sect_bbox_ap']) for row in data if row['Mode'] == 'val_mAP']
    kpt_ap_5_95 = [float(row['sect_kpt_ap']) for row in data if row['Mode'] == 'val_mAP']
    epochs = list(range(len(bbox_ap_5_95)))
    plt.plot(epochs, bbox_ap_5_95, label='SM_bbox_ap_5_95')
    plt.plot(epochs, kpt_ap_5_95, label='SM_kpt_ap_5_95')
    plt.xlabel('Epochs')
    plt.ylabel('Average Precision (AP)')
    plt.title('Validation mAP Metrics')
    plt.legend()
    plt.savefig(os.path.join(SAVE_FOLDER,'SM_train_mAP_losses.png'))
    plt.close()

    return 
