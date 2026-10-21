"""Print the original model's tensor shapes and matching for one real image."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import torch
from main import get_args_parser
from models import build_model
import models.backbone as backbone
from datasets import build_dataset
from util.misc import collate_fn

args = get_args_parser().parse_args()
backbone.is_main_process = lambda: False
model, criterion, post = build_model(args)
state = torch.load(args.resume, map_location='cpu', weights_only=False)
model.load_state_dict(state['model'], strict=True)
model.to(args.device).eval()
criterion.to(args.device)
data = build_dataset('val', args)
samples, targets = collate_fn([data[0]])
targets = [{k:v.to(args.device) for k,v in t.items()} for t in targets]
trace = {'image_id':int(targets[0]['image_id']), 'input':list(samples.tensors.shape),
         'padding_mask':list(samples.mask.shape), 'ground_truth_objects':len(targets[0]['labels'])}
def projection_hook(module, inputs, output):
    trace['backbone_feature'] = list(inputs[0].shape)
    trace['projected_feature'] = list(output.shape)
def transformer_hook(module, inputs, output):
    trace['decoder_all_layers'] = list(output[0].shape)
    trace['encoder_memory_spatial'] = list(output[1].shape)
model.input_proj.register_forward_hook(projection_hook)
model.transformer.register_forward_hook(transformer_hook)
with torch.no_grad():
    output = model(samples.to(args.device))
    pairs = criterion.matcher(output, targets)[0]
    trace['pred_logits'] = list(output['pred_logits'].shape)
    trace['pred_boxes'] = list(output['pred_boxes'].shape)
    trace['matched_query_ids'] = pairs[0].tolist()
    trace['matched_target_indices'] = pairs[1].tolist()
    trace['unmatched_queries'] = args.num_queries-len(pairs[0])
    trace['loss_terms'] = {k:float(v) for k,v in criterion(output,targets).items()}
print(json.dumps(trace,indent=2))
if args.output_dir:
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    (out/'tensor-trace.json').write_text(json.dumps(trace,indent=2)+'\n')
