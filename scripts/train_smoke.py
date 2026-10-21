"""Run the official training loop on 16 real COCO train images, then reload."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from main import get_args_parser
from models import build_model
from datasets import build_dataset
from engine import train_one_epoch
from util.misc import collate_fn

args = get_args_parser().parse_args()
out = Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
random.seed(args.seed)
model, criterion, post = build_model(args)
model.to(args.device)
criterion.to(args.device)
dataset = build_dataset('train', args)
subset = Subset(dataset, range(16))
loader = DataLoader(subset, batch_size=2, shuffle=False, collate_fn=collate_fn, num_workers=0)
groups = [
    {'params': [p for n,p in model.named_parameters() if 'backbone' not in n and p.requires_grad]},
    {'params': [p for n,p in model.named_parameters() if 'backbone' in n and p.requires_grad], 'lr': args.lr_backbone}]
optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
history = []
def record_loss(module, inputs, result):
    history.append({k: float(v.detach()) for k,v in result.items()})
criterion.register_forward_hook(record_loss)
before = model.class_embed.weight.detach().clone()
torch.cuda.synchronize()
started = time.monotonic()
stats = train_one_epoch(model, criterion, loader, optimizer, torch.device(args.device), 0, args.clip_max_norm)
torch.cuda.synchronize()
elapsed = time.monotonic()-started
change = float((model.class_embed.weight-before).abs().max())
assert change > 0
checkpoint = out/'checkpoint.pth'
torch.save({'model':model.state_dict(), 'optimizer':optimizer.state_dict(), 'args':vars(args),
            'processed_images':16, 'steps':8, 'purpose':'training smoke only, not converged'}, checkpoint)
saved = torch.load(checkpoint, map_location=args.device, weights_only=True)
model.load_state_dict(saved['model'], strict=True)
optimizer.load_state_dict(saved['optimizer'])
model.eval()
samples, targets = next(iter(loader))
with torch.no_grad():
    result = model(samples.to(args.device))
assert result['pred_logits'].shape == (2,100,92)
assert result['pred_boxes'].shape == (2,100,4)
assert torch.isfinite(result['pred_boxes']).all()
stats.update({'processed_images':16,'optimizer_steps':8,'seed':args.seed,
              'train_image_ids':dataset.ids[:16], 'elapsed_seconds':elapsed,
              'classifier_max_parameter_change':change, 'strict_reload':True,
              'initialization':'ImageNet ResNet50 V1; random Transformer and detection heads',
              'scope':'training pipeline verification only; no accuracy claim',
              'prediction_shapes':{k:list(v.shape) for k,v in result.items() if isinstance(v,torch.Tensor)}})
(out/'training_history.json').write_text(json.dumps(history,indent=2)+'\n')
assert len(history) == 8
(out/'metrics.json').write_text(json.dumps(stats,indent=2)+'\n')
print(json.dumps(stats,indent=2),flush=True)
