"""
把 SCRFD-tiny 的 best.pt 在 WIDER val 上的检测结果导出为官方评估器可读的格式。

输出布局（与 wondervictor/WiderFace-Evaluation 一致）：
    <out-dir>/<event>/<image_stem>.txt
    每个 txt:
        第 1 行: <该图相对路径，形如 0--Parade/xxx.jpg>
        第 2 行: <检测框数量>
        之后每行: x1 y1 w h score      # 原图坐标系，x1 y1 为左上角，w h 为宽高

注意：
- 官方评估器的 image_eval() 会把 (x1,y1,x2,y2) 转成 (x1,y1,x2+w,y2+h)，
  因此这里必须写 **w/h 而不是 x2/y2**。
- 框必须映射回 **原图坐标系**（推理在 input_size 空间完成，需要反算 letterbox 缩放与填充）。
- 默认沿用历史 resize 和 NMS。`--protocol fixed-letterbox` 使用实际取整比例和补边反算，
  在裁到原图之后做 NMS，用于统一口径的独立导出。两种模式都保留 SCRFD 的原始 RGB 和黑边。
"""
import argparse
import re
import os
import sys

import cv2
import numpy
import torch
from torchvision.ops import nms as box_nms
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nets import nn
from utils import util
from utils.dataset import resize as letterbox_resize


def _load_event_names(gt_dir):
    """从 wider_face_val.mat 读出事件名列表（用于扁平布局的前缀匹配）。"""
    try:
        from scipy.io import loadmat
        mat = loadmat(os.path.join(gt_dir, 'wider_face_val.mat'))
        return [str(e[0][0]) for e in mat['event_list']]
    except Exception as exc:  # pragma: no cover
        print('WARN cannot load event names from %s: %s' % (gt_dir, exc), file=sys.stderr)
        return []


def _fixed_letterbox(image, size, no_upscale):
    height, width = image.shape[:2]
    scale = size / max(height, width)
    if no_upscale:
        scale = min(1.0, scale)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (size - new_w) // 2, (size - new_h) // 2
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, top, size - new_h - top, left, size - new_w - left, cv2.BORDER_CONSTANT)
    return padded, (new_w / width, new_h / height), (left, top)


def _decode_fixed(outputs, generator):
    cls, loc, _ = outputs
    anchors = generator.make_anchors([head.shape[-2:] for head in cls], device=cls[0].device)
    boxes, scores = [], []
    for c, l, a, stride in zip(cls, loc, anchors, generator.strides):
        centers = (a[:, :2] + a[:, 2:]) / 2
        boxes.append(util.distance2box(centers, l[0].permute(1, 2, 0).reshape(-1, 4) * stride[0]))
        scores.append(c[0].permute(1, 2, 0).reshape(-1).sigmoid())
    return torch.cat(boxes), torch.cat(scores)


def _fixed_detections(boxes, scores, shape, scale, pad, conf_threshold, nms_threshold):
    if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
        raise ValueError('Non-finite SCRFD prediction')
    above = scores > conf_threshold
    boxes = (boxes[above] - boxes.new_tensor(pad * 2)) / boxes.new_tensor(scale * 2)
    scores = scores[above]
    height, width = shape
    boxes[:, 0::2].clamp_(0, width - 1)
    boxes[:, 1::2].clamp_(0, height - 1)
    valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
    boxes, scores = boxes[valid], scores[valid]
    keep = box_nms(boxes, scores, nms_threshold)
    return torch.cat((boxes[keep], scores[keep, None]), dim=1).tolist()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='checkpoint，如 /runs/xxx/best.pt')
    ap.add_argument('--images-root', required=True, help='含 <event>/<image>.jpg 的目录')
    ap.add_argument('--out', required=True, help='预测 txt 输出根目录')
    ap.add_argument('--input-size', default=320, type=int)
    ap.add_argument('--protocol', choices=('historical', 'fixed-letterbox'), default='historical',
                    help='historical 保留原有行为；fixed-letterbox 在原图坐标裁剪后执行 NMS')
    ap.add_argument('--no-upscale', action='store_true', help='fixed-letterbox 模式不放大小图')
    ap.add_argument('--nms-threshold', type=float, help='fixed-letterbox 模式的 NMS IoU，默认 0.4')
    ap.add_argument('--conf-threshold', default=0.02, type=float,
                    help='与 NMS 默认一致的低阈值，评估器会自己做阈值扫描')
    ap.add_argument('--limit', default=0, type=int, help='调试：只处理前 N 张')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--gt-dir', default=None,
                    help='ground_truth 目录（含 wider_face_val.mat），用于扁平布局下解新事件名；'
                         '默认取本仓库 tools/widerface_evaluation/ground_truth')
    args = ap.parse_args(argv)
    fixed = args.protocol == 'fixed-letterbox'
    if fixed:
        if args.input_size <= 0 or args.input_size % 32:
            ap.error('fixed-letterbox requires a positive --input-size divisible by 32')
        if args.nms_threshold is None:
            args.nms_threshold = 0.4
        if not 0 <= args.conf_threshold <= 1 or not 0 <= args.nms_threshold <= 1 or args.limit < 0:
            ap.error('fixed-letterbox thresholds must be in [0, 1] and --limit must be non-negative')
        if os.path.exists(args.out) and os.listdir(args.out):
            raise FileExistsError(f'Use an empty output folder: {args.out}')
    elif args.no_upscale or args.nms_threshold is not None:
        ap.error('--no-upscale and --nms-threshold require --protocol fixed-letterbox')

    if args.gt_dir is None:
        here = os.path.dirname(os.path.abspath(__file__))
        args.gt_dir = os.path.join(here, 'widerface_evaluation', 'ground_truth')

    # 历史 .pt 序列化了模型对象，只加载来源和摘要已核对的本仓库权重。
    model = torch.load(args.ckpt, map_location='cpu' if fixed else args.device, weights_only=False)
    model = model['model'].float().to(args.device).eval()
    if not fixed:
        args_yaml = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'utils', 'args.yaml')
        with open(args_yaml, errors='ignore') as file:
            params = yaml.safe_load(file)
        params['face_anchors']['sizes'] = [s * args.input_size / 640 for s in params['face_anchors']['sizes']]
        nms = util.NMS(params, conf_threshold=args.conf_threshold)

    # 收集图片。支持两种布局：
    #   (b) 分事件子目录：images/val/<event>/<image>.jpg（WIDER 原始布局）
    #   (a) 扁平：images/val/<event>_<image>.jpg（本仓库 build_from_gt.py 的产物，
    #       把 '/' 换成 '_'）。因事件名自身可能含 '_'（如 5--Car_Accident），
    #       扁平布局下用 ground-truth 的事件表做最长前缀匹配，不靠拆分猜测。
    items = []
    root = args.images_root
    events = _load_event_names(args.gt_dir)

    def split_flat(name):
        """返回 (event, original_basename)"""
        best = None
        for ev in events:
            if name.startswith(ev + '_'):
                if best is None or len(ev) > len(best):
                    best = ev
        if best is not None:
            return best, name[len(best) + 1:]
        # 回退：取 '--' 之后到第一个 '_' 之前，拼成 'N--Name' 形状（可能不完美）
        m = re.match(r'^(\d+--[^_]+)_(.+)$', name)
        if m:
            return m.group(1), m.group(2)
        return 'unknown', name

    for entry in sorted(os.listdir(root)):
        full = os.path.join(root, entry)
        if os.path.isdir(full):
            for name in sorted(os.listdir(full)):
                if name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    items.append((entry, name, os.path.join(full, name)))
        elif entry.lower().endswith(('.jpg', '.jpeg', '.png')):
            ev, orig = split_flat(entry)
            items.append((ev, orig, full))
    if args.limit:
        items = items[:args.limit]
    if fixed:
        keys = {(event, os.path.splitext(name)[0]) for event, name, _ in items}
        if not items or len(keys) != len(items) or any(event == 'unknown' for event, _, _ in items):
            raise ValueError('Expected unique WIDER event/image keys for fixed-letterbox export')
    print('images to process:', len(items))
    if items:
        n_unknown = sum(1 for e, _, _ in items if e == 'unknown')
        print('events resolved:', len(set(e for e, _, _ in items)), 'unknown:', n_unknown)

    n_boxes = n_empty = upscaled = would_upscale = 0
    for idx, (event, name, path) in enumerate(items):
        image = cv2.imread(path)
        if image is None:
            if fixed:
                raise ValueError(f'Cannot read validation image: {path}')
            print('WARN cannot read', path, file=sys.stderr)
            continue
        h0, w0 = image.shape[:2]

        if fixed:
            resized, scale, pad = _fixed_letterbox(image, args.input_size, args.no_upscale)
            upscaled += int(max(scale) > 1)
            would_upscale += int(max(h0, w0) < args.input_size)
        else:
            resized, ratio, pad = letterbox_resize(image, args.input_size)
        sample = resized.transpose((2, 0, 1))[::-1]      # HWC->CHW, BGR->RGB
        sample = numpy.ascontiguousarray(sample, dtype='float32')
        sample = torch.from_numpy(sample).unsqueeze(0).to(args.device)

        with torch.no_grad():
            outputs = model(sample)
            if fixed:
                boxes, scores = _decode_fixed(outputs, model.head.anchor_generator)
                det = _fixed_detections(boxes, scores, (h0, w0), scale, pad, args.conf_threshold, args.nms_threshold)
            else:
                det = _historical_detections(nms(outputs), (h0, w0), ratio, pad)

        out_dir = os.path.join(args.out, event)
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(name)[0]
        with open(os.path.join(out_dir, stem + '.txt'), 'x' if fixed else 'w',
                  encoding='utf-8', newline='\n' if fixed else None) as f:
            f.write('%s/%s\n' % (event, name))
            f.write('%d\n' % len(det))
            for x1, y1, x2, y2, s in det:
                # 官方评估器期望 w/h
                f.write('%.4f %.4f %.4f %.4f %.6f\n' % (x1, y1, x2 - x1, y2 - y1, s))

        n_boxes += len(det)
        n_empty += int(len(det) == 0)
        if (idx + 1) % 200 == 0:
            print('  processed %d/%d' % (idx + 1, len(items)))

    if fixed:
        print(f'WIDER letterbox: size={args.input_size} no_upscale={args.no_upscale} '
              f'images={len(items)} upscaled={upscaled} would_upscale={would_upscale}')
    print('done. images=%d boxes=%d empty=%d' % (len(items), n_boxes, n_empty))


def _historical_detections(outputs, shape, ratio, pad):
    # 原协议在输入空间执行 NMS，随后才按历史 ratio 和半像素补边量反算。
    det = outputs[0][0].float().cpu().numpy()
    if len(det):
        det = det[:, :5]
        h0, w0 = shape
        det[:, [0, 2]] -= pad[0]
        det[:, [1, 3]] -= pad[1]
        det[:, :4] /= ratio
        det[:, :4:2] = numpy.clip(det[:, :4:2], 0, w0 - 1)
        det[:, 1:4:2] = numpy.clip(det[:, 1:4:2], 0, h0 - 1)
        keep = (det[:, 2] > det[:, 0]) & (det[:, 3] > det[:, 1])
        det = det[keep]
    return det


if __name__ == '__main__':
    main()
