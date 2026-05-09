import os
import xml.etree.ElementTree as ET
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import defaultdict


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'running on: {device}')

DATASET_ROOT = './DL Assignment Dataset'

# only sequences that have car, pedestrian and cyclist
train_sequences = ['VideoSeven', 'Video11', 'Video17', 'Video18', 'Video16', 'Video12']
val_sequences   = ['VideoThree']
test_sequences  = ['VideoFive', 'Video15']

CLASSES = ['background', 'Car', 'Pedestrian', 'Cyclist']
label_map = {name: i for i, name in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

EPOCHS = 10
LR = 0.0005


# KITTI 2011_09_26 camera 2 calibration
# source: KITTI raw data development kit
P2 = np.array([
    [7.215377e+02, 0.000000e+00, 6.095593e+02, 4.485728e+01],
    [0.000000e+00, 7.215377e+02, 1.728540e+02, 2.163791e-01],
    [0.000000e+00, 0.000000e+00, 1.000000e+00, 2.745884e-03]
], dtype=np.float32)

R0_rect = np.array([
    [ 9.999239e-01,  9.837760e-03, -7.445048e-03],
    [-9.869795e-03,  9.999421e-01, -4.278459e-03],
    [ 7.402527e-03,  4.351614e-03,  9.999631e-01]
], dtype=np.float32)

Tr_velo_to_cam = np.array([
    [ 7.533745e-03, -9.999714e-01, -6.166020e-04, -4.069766e-03],
    [ 1.480249e-02,  7.280733e-04, -9.998902e-01, -7.631618e-02],
    [ 9.998621e-01,  7.523790e-03,  1.480755e-02, -2.717806e-01]
], dtype=np.float32)


# Helper function to get the path to the images and labels for any given sequence
def get_sequence_paths(video_folder):
    base = os.path.join(DATASET_ROOT, video_folder)
    img_dir, xml_path = None, None

    for root, dirs, files in os.walk(base):
        if 'data' in dirs and 'image_02' in root:
            img_dir = os.path.join(root, 'data')
        if 'tracklet_labels.xml' in files:
            xml_path = os.path.join(root, 'tracklet_labels.xml')

    return img_dir, xml_path


def parse_tracklets(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    frame_annots = defaultdict(list)

    for item in root.iter('item'):
        obj_type = item.findtext('objectType')

        if obj_type not in label_map or obj_type == 'background':
            continue

        h = float(item.findtext('h'))
        w = float(item.findtext('w'))
        l = float(item.findtext('l'))
        first_frame = int(item.findtext('first_frame'))

        poses = item.find('poses')
        if poses is None:
            continue

        for idx, pose in enumerate(poses.findall('item')):
            tx = float(pose.findtext('tx'))
            ty = float(pose.findtext('ty'))
            tz = float(pose.findtext('tz'))
            rz = float(pose.findtext('rz'))
            frame_annots[first_frame + idx].append((obj_type, h, w, l, tx, ty, tz, rz))

    return frame_annots


def project_3d_to_2d(h, w, l, tx, ty, tz, rz):
    # build the 8 corners of the 3d bounding box
    corners = np.array([
        [ l/2,  l/2, -l/2, -l/2,  l/2,  l/2, -l/2, -l/2],
        [ 0,    0,    0,    0,   -h,   -h,   -h,   -h  ],
        [ w/2, -w/2, -w/2,  w/2,  w/2, -w/2, -w/2,  w/2]
    ])

    R = np.array([
        [ np.cos(rz), -np.sin(rz), 0],
        [ np.sin(rz),  np.cos(rz), 0],
        [0,            0,           1]
    ])
    corners = R @ corners
    corners[0] += tx
    corners[1] += ty
    corners[2] += tz

    corners_h = np.vstack([corners, np.ones((1, 8))])
    cam_coords = Tr_velo_to_cam @ corners_h

    R0_4x4 = np.eye(4)
    R0_4x4[:3, :3] = R0_rect
    cam_coords = R0_4x4 @ np.vstack([cam_coords, np.ones((1, 8))])

    img_coords = P2 @ cam_coords[:4]
    img_coords[:2] /= img_coords[2]

    if np.any(cam_coords[2] <= 0):
        return None

    xs = img_coords[0]
    ys = img_coords[1]

    x1, y1 = float(np.min(xs)), float(np.min(ys))
    x2, y2 = float(np.max(xs)), float(np.max(ys))

    if x2 - x1 < 2 or y2 - y1 < 2:
        return None

    return [x1, y1, x2, y2]


class KITTIDataset(Dataset):
    def __init__(self, sequences, transforms=None):
        self.transforms = transforms
        self.samples = []

        for seq in sequences:
            img_dir, xml_path = get_sequence_paths(seq)

            if img_dir is None or xml_path is None:
                print(f'warning: missing data for {seq}, skipping')
                continue

            annots = parse_tracklets(xml_path)
            img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.png')])

            for fname in img_files:
                frame_idx = int(fname.replace('.png', ''))
                frame_annots = annots.get(frame_idx, [])
                self.samples.append((os.path.join(img_dir, fname), frame_annots))

        print(f'loaded {len(self.samples)} frames total')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, frame_annots = self.samples[idx]
        img = Image.open(img_path).convert('RGB')

        boxes, labels = [], []

        for obj_type, h, w, l, tx, ty, tz, rz in frame_annots:
            if obj_type not in label_map:
                continue

            box = project_3d_to_2d(h, w, l, tx, ty, tz, rz)
            if box is None:
                continue

            img_w, img_h = img.size
            x1 = max(0, min(box[0], img_w))
            y1 = max(0, min(box[1], img_h))
            x2 = max(0, min(box[2], img_w))
            y2 = max(0, min(box[3], img_h))

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(label_map[obj_type])

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros(0, dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        target = {'boxes': boxes, 'labels': labels}

        if self.transforms:
            img = self.transforms(img)

        return img, target


def get_transforms():
    return T.Compose([
        T.Resize((375, 1242)),
        T.ToTensor(),
        # imagenet values since the backbone was pretrained on imagenet
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


# default collate breaks with variable number of boxes per image
def collate_fn(batch):
    return tuple(zip(*batch))


def show_ground_truth(dataset, num_images=4):
    colours = {1: 'red', 2: 'green', 3: 'blue'}
    names = {1: 'Car', 2: 'Pedestrian', 3: 'Cyclist'}

    valid_idxs = [i for i, (_, a) in enumerate(dataset.samples) if len(a) > 0]

    fig, axes = plt.subplots(1, num_images, figsize=(20, 5))
    fig.suptitle('Ground Truth Verification')

    for ax_idx, sample_idx in enumerate(valid_idxs[:num_images]):
        img, target = dataset[sample_idx]

        img_np = img.permute(1, 2, 0).numpy()
        img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img_np = np.clip(img_np, 0, 1)

        axes[ax_idx].imshow(img_np)

        for box, label in zip(target['boxes'], target['labels']):
            x1, y1, x2, y2 = box.tolist()
            lid = label.item()
            colour = colours.get(lid, 'white')
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2, edgecolor=colour, facecolor='none'
            )
            axes[ax_idx].add_patch(rect)
            axes[ax_idx].text(x1, y1 - 5, names.get(lid, '?'), color=colour, fontsize=8)

        axes[ax_idx].axis('off')

    plt.tight_layout()
    plt.savefig('ground_truth_check.png', dpi=150)
    plt.show()


def build_model(num_classes):
    model = fasterrcnn_resnet50_fpn(weights='DEFAULT')

    for param in model.backbone.parameters():
        param.requires_grad = False

    # swap out the head for our number of classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def train_one_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0

    for imgs, targets in loader:
        imgs = [img.to(device) for img in imgs]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(imgs, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()

    return total_loss / len(loader)


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0


def evaluate(model, loader, iou_thresh=0.5):
    model.eval()
    all_ious = []
    class_correct = defaultdict(int)
    class_total = defaultdict(int)

    with torch.no_grad():
        for imgs, targets in loader:
            imgs = [img.to(device) for img in imgs]
            preds = model(imgs)

            for pred, target in zip(preds, targets):
                gt_boxes  = target['boxes'].numpy()
                gt_labels = target['labels'].numpy()
                pred_boxes  = pred['boxes'].cpu().numpy()
                pred_labels = pred['labels'].cpu().numpy()
                pred_scores = pred['scores'].cpu().numpy()

                keep = pred_scores > 0.5
                pred_boxes  = pred_boxes[keep]
                pred_labels = pred_labels[keep]

                for gt_box, gt_label in zip(gt_boxes, gt_labels):
                    class_total[gt_label] += 1
                    best_iou = 0

                    for pb, pl in zip(pred_boxes, pred_labels):
                        if pl != gt_label:
                            continue
                        iou = compute_iou(gt_box, pb)
                        if iou > best_iou:
                            best_iou = iou

                    all_ious.append(best_iou)
                    if best_iou >= iou_thresh:
                        class_correct[gt_label] += 1

    avg_iou = np.mean(all_ious) if all_ious else 0.0
    print(f'\naverage IoU: {avg_iou:.4f}')

    for cls_id, name in enumerate(CLASSES[1:], 1):
        total   = class_total[cls_id]
        correct = class_correct[cls_id]
        recall  = correct / total if total > 0 else 0
        print(f'{name}: {correct}/{total} detected  (recall@0.5: {recall:.3f})')

    return avg_iou


def show_predictions(model, dataset, num_images=4):
    model.eval()
    colours = {1: 'red', 2: 'green', 3: 'blue'}
    names   = {1: 'Car', 2: 'Pedestrian', 3: 'Cyclist'}

    valid_idxs = [i for i, (_, a) in enumerate(dataset.samples) if len(a) > 0]

    fig, axes = plt.subplots(num_images, 2, figsize=(20, num_images * 4))
    fig.suptitle('Ground Truth (left)  vs  Predictions (right)')

    for row, sample_idx in enumerate(valid_idxs[:num_images]):
        img, target = dataset[sample_idx]

        img_np = img.permute(1, 2, 0).numpy()
        img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img_np = np.clip(img_np, 0, 1)

        # ground truth side
        axes[row, 0].imshow(img_np)
        for box, label in zip(target['boxes'], target['labels']):
            x1, y1, x2, y2 = box.tolist()
            lid = label.item()
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2, edgecolor=colours.get(lid, 'white'), facecolor='none'
            )
            axes[row, 0].add_patch(rect)
            axes[row, 0].text(x1, y1 - 5, names.get(lid, '?'), color=colours.get(lid, 'white'), fontsize=8)
        axes[row, 0].set_title('ground truth')
        axes[row, 0].axis('off')

        # prediction side
        with torch.no_grad():
            pred = model([img.to(device)])[0]

        axes[row, 1].imshow(img_np)
        for box, label, score in zip(pred['boxes'].cpu(), pred['labels'].cpu(), pred['scores'].cpu()):
            if score < 0.5:
                continue
            x1, y1, x2, y2 = box.tolist()
            lid = label.item()
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2, edgecolor='yellow', facecolor='none'
            )
            axes[row, 1].add_patch(rect)
            axes[row, 1].text(x1, y1 - 5, f'{names.get(lid, "?")} {score:.2f}', color='yellow', fontsize=8)
        axes[row, 1].set_title('predictions')
        axes[row, 1].axis('off')

    plt.tight_layout()
    plt.savefig('predictions_vs_gt.png', dpi=150)
    plt.show()


if __name__ == '__main__':
    transforms = get_transforms()

    train_dataset = KITTIDataset(train_sequences, transforms=transforms)
    val_dataset   = KITTIDataset(val_sequences,   transforms=transforms)
    test_dataset  = KITTIDataset(test_sequences,  transforms=transforms)

    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True,  collate_fn=collate_fn)
    val_loader   = DataLoader(val_dataset,   batch_size=2, shuffle=False, collate_fn=collate_fn)
    test_loader  = DataLoader(test_dataset,  batch_size=2, shuffle=False, collate_fn=collate_fn)

    # check boxes look right before wasting time training
    show_ground_truth(train_dataset)

    model = build_model(NUM_CLASSES).to(device)

    # only pass unfrozen params to the optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=LR)

    train_losses = []
    val_ious     = []

    for epoch in range(EPOCHS):
        loss = train_one_epoch(model, train_loader, optimizer)
        train_losses.append(loss)
        print(f'epoch {epoch+1}/{EPOCHS}  |  loss: {loss:.4f}')

        if (epoch + 1) % 3 == 0:
            iou = evaluate(model, val_loader)
            val_ious.append(iou)

    # loss curve
    plt.figure()
    plt.plot(train_losses, marker='o')
    plt.title('Training Loss - Task 2')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.tight_layout()
    plt.savefig('task2_loss.png', dpi=150)
    plt.show()

    # final test set evaluation
    print('\n--- test set results ---')
    evaluate(model, test_loader)

    # visual comparison on test set
    show_predictions(model, test_dataset)

    torch.save(model.state_dict(), 'kitti_model.pth')
    print('done - model saved')
