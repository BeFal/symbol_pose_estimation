import torch, torchvision, json
from pathlib import Path
from tqdm import tqdm
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


######################################################
## Loads Model and saves Predictions in Coco-Format ##
######################################################
def make_test_pred(SCORE_THRES, CUDA_GPU, gt_image_folder, gt_labels_path, model, save_folder, format):  

    if format == "full": 
        pred_name = "test_predictions_full_coco.json"
    if format == "kpts": 
        pred_name = "test_predictions_kpts.json"
    if format == "bbox": 
        pred_name = "test_predictions_bbox.json"
    if format == "val": 
        pred_name = "val_predictions.json"

    save_location = Path.joinpath(Path(save_folder), pred_name)
    results = []

    with open(str(gt_labels_path), "r") as fw:
        images = json.load(fw)["images"]

    model.to(CUDA_GPU).eval()
    for p in tqdm(images):
        file_name = (p["file_name"])
        img_path = Path.joinpath(Path(gt_image_folder), file_name)

        image_id = p["id"]
        img = torchvision.io.read_image(str(img_path))
        image = img/255.0
        image = torch.unsqueeze(image, 0).to(CUDA_GPU)

        with torch.torch.no_grad():
            pred = model(image)[0]

        kps_pred = pred["keypoints"]
        labels_pred = pred["labels"]
        bbox_pred = pred["boxes"]
        scores_pred = pred["scores"]

        ## Filter only predictions with an confidence score above or equal to threshold
        idx = torch.where(scores_pred >= SCORE_THRES)[0]
        kps_pred = kps_pred[idx].cpu().numpy()
        labels_pred = labels_pred[idx].cpu().numpy()
        bbox_pred = bbox_pred[idx].cpu().numpy()
        scores_pred = scores_pred[idx].cpu().numpy()
           
        ## Iterate over all predictions
        for kps, bbox, label, scores in zip(kps_pred, bbox_pred, labels_pred, scores_pred):

            output_file = {}
            output_file["image_id"] = image_id
            output_file["category_id"] = label
            output_file["score"] = scores

            x1, y1, x2, y2 = bbox
            w, h = x2-x1, y2-y1
            output_file["bbox"] = [x1, y1, w, h]

            kps_flat = []
            for x, y, v in kps:
                kps_flat.extend([x, y, v])
            output_file["keypoints"] = kps_flat

            results.append(output_file)
        
    ### make predictions in Full-COCO-format ###
    if format == "full" or format == "val": 
        with open(gt_labels_path, 'r') as gt_file:
            gt_data = json.load(gt_file)
        
        coco_pred = {}
        coco_pred['licenses'] = gt_data['licenses']
        coco_pred['info'] = gt_data['info']
        coco_pred['categories'] = gt_data['categories']
        coco_pred['images'] = gt_data['images']

        coco_pred['annotations'] = []
        id = 0 
        for prediction in results:
            annotation = {
                'id': int(id),
                'image_id': int(prediction['image_id']),
                'category_id': int(prediction['category_id']),
                'score': float(prediction['score']),
                'segmentation': [],
                'area': float(prediction['bbox'][2]*prediction['bbox'][3]),
                'bbox': [float(coord) for coord in prediction['bbox']],
                'iscrowd': 0,
                'attributes': {"occluded": False},
                'keypoints': [float(kpt) for kpt in prediction['keypoints']],
                'num_keypoints': int(6)
            }
            coco_pred['annotations'].append(annotation)
            id += 1

    ### Make to COCO-KPT-Format  ### 
    if format == "kpts": 
        coco_pred = []
        id = 0 
        for prediction in results:
            annotation = {
                'image_id': int(prediction['image_id']),
                'category_id': int(prediction['category_id']),
                'keypoints': [float(kpt) for kpt in prediction['keypoints']],
                'score': float(prediction['score']),
            }
            coco_pred.append(annotation)
            id += 1

    ### Make to BBOX-Format  ### 
    if format == "bbox": 
        coco_pred = []
        id = 0 
        for prediction in results:
            annotation = {
                'image_id': int(prediction['image_id']),
                'category_id': int(prediction['category_id']),
                'bbox': [float(coord) for coord in prediction['bbox']],
                'score': float(prediction['score']),
            }
            coco_pred.append(annotation)
            id += 1


    ## Save and return path
    with open(save_location, "w") as f:
        json.dump(coco_pred, f)

    return save_location
        

#################################
## COCO evaluation with pycoco ##
#################################
def coco_evaluate(prediction_path, gt_path, custom_kpt_oks_sigmas, iou_type, catIds):
    ## Load the Ground Truth COCO file
    coco_gt = COCO(gt_path)
    coco_pred = COCO(prediction_path)

    ## Create a COCOeval object
    coco_eval = COCOeval(coco_gt, coco_pred, iouType=iou_type)  #'bbox', 'keypoints'

    if iou_type == "keypoints":
        coco_eval.params.kpt_oks_sigmas = np.array(custom_kpt_oks_sigmas) 
    
    if any(isinstance(element, int) for element in catIds):
        coco_eval.params.catIds = catIds  

    ## Run evaluation
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

        
    
    if iou_type == "keypoints": 
        ap_50 = coco_eval.stats[1]
        ap_75 = coco_eval.stats[2]
        ap_5_95 = coco_eval.stats[0]
        
        ar_50 = coco_eval.stats[6]
        ar_75 = coco_eval.stats[7]
        ar_5_95 = coco_eval.stats[5]
        
    if iou_type == "bbox": 
        ap_50 = coco_eval.stats[1]
        ap_75 = coco_eval.stats[2]
        ap_5_95 = coco_eval.stats[0]
        
        ar_50 = 0
        ar_75 = 0
        ar_5_95 = coco_eval.stats[8]
        

    return ap_50, ap_75, ap_5_95, ar_50, ar_75, ar_5_95


