"""Evidence wrapper around the unchanged official DETR evaluation loop."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import hashlib
import json
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image, ImageDraw
from main import get_args_parser
from models import build_model
import models.backbone as backbone
from datasets import build_dataset
from engine import evaluate
from datasets.coco_eval import CocoEvaluator
from util.misc import collate_fn


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def main():
    args = get_args_parser().parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    # Full checkpoint replaces every backbone parameter; avoid a redundant download.
    backbone.is_main_process = lambda: False
    model, criterion, post = build_model(args)
    checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
    print(model.load_state_dict(checkpoint['model'], strict=True), flush=True)
    model.to(args.device)
    criterion.to(args.device)
    dataset = build_dataset('val', args)
    assert len(dataset) == 5000, 'Full COCO val2017 required'
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate_fn)
    manifest = {'args': vars(args), 'checkpoint_sha256': sha(args.resume),
                'annotation_sha256': sha(Path(args.coco_path)/'annotations/instances_val2017.json'),
                'torch': torch.__version__, 'device': torch.cuda.get_device_name(),
                'requested_images': len(dataset), 'scope': 'official pretrained R50, full val2017',
                'upstream_commit': '29901c51d7fe8712168b8d0d64351170bc0f83e0'}
    # This is validation reproduction, not a claimed untouched test set.
    with (out/'freeze_manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2)
    predictions = []
    rows = []
    original_update = CocoEvaluator.update

    def record_update(self, results):
        predictions.extend(self.prepare_for_coco_detection(results))
        for image_id, result in results.items():
            rows.append({'image_id': image_id, 'predictions': len(result['scores']), 'status': 'success'})
            # Fixed first three images, no score-based sample selection.
            if len(rows) <= 3:
                info = dataset.coco.imgs[image_id]
                im = Image.open(Path(args.coco_path)/'val2017'/info['file_name']).convert('RGB')
                draw = ImageDraw.Draw(im)
                for score, label, box in zip(result['scores'], result['labels'], result['boxes']):
                    if float(score) >= .7:
                        x0,y0,x1,y1 = box.tolist()
                        draw.rectangle((x0,y0,x1,y1), outline='red', width=3)
                        name = dataset.coco.cats.get(int(label), {'name': str(int(label))})['name']
                        draw.text((x0, max(0,y0-12)), f'{name} {float(score):.2f}', fill='red')
                im.save(out/f'sample_{image_id:012d}.jpg')
        return original_update(self, results)

    CocoEvaluator.update = record_update
    torch.cuda.synchronize()
    started = time.monotonic()
    stats, evaluator = evaluate(model, criterion, post, loader, dataset.coco, torch.device(args.device), str(out))
    torch.cuda.synchronize()
    elapsed = time.monotonic()-started
    assert len(rows) == 5000 and len({r['image_id'] for r in rows}) == 5000
    stats.update({'requested': 5000, 'successful': len(rows), 'failed': 0,
                  'elapsed_seconds_including_coco_evaluation': elapsed,
                  'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'note': 'Elapsed includes data loading, losses, prediction serialization and COCO metrics; not inference-only latency.'})
    (out/'metrics.json').write_text(json.dumps(stats, indent=2)+'\n')
    (out/'predictions.json').write_text(json.dumps(predictions)+'\n')
    with (out/'per_image.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['image_id','predictions','status']); writer.writeheader(); writer.writerows(rows)
    torch.save(evaluator.coco_eval['bbox'].eval, out/'eval.pth')
    print(json.dumps(stats, indent=2), flush=True)

if __name__ == '__main__':
    main()
