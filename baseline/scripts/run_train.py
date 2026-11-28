"""Stage 2: retrain SR (alpha = 0.8) or the ChfL baseline (alpha = 0) with the authors' own trainer.

Wraps trainer.trainer_parser from https://github.com/wbshu/SR and adds only what free Colab needs:
  * resume from a checkpoint on Google Drive (sessions disconnect),
  * a wall-clock limit that saves and exits cleanly before Colab kills the session,
  * validation every N epochs instead of every epoch,
  * disk-based ("h_") data loaders for FDST, whose in-memory loaders need about 29 GB of RAM,
  * a CSV log instead of Weights & Biases.
The model, loss, optimiser, learning rate, crop sizes, strider and epoch counts are the authors' settings.

Usage (from the repo root):
  python run_train.py --dataset MALL --coeff 0.8 --out /content/drive/MyDrive/.../stage2
"""
import argparse, copy, csv, json, os, random, sys, time

import numpy as np
import torch
from torch.utils.data import DataLoader as _TorchDataLoader

sys.path.insert(0, os.getcwd())
import trainer  # noqa: E402  (authors' module)

PAPER_EPOCHS = {'FDST': 200, 'MALL': 500, 'UCSD': 1000, 'VENICE': 1000}
DEFAULT_VAL_INTERVAL = {'FDST': 10, 'MALL': 10, 'UCSD': 20, 'VENICE': 10}
PAPER_MAE = {'FDST': (1.63, 1.27), 'MALL': (1.63, 1.43), 'UCSD': (0.92, 0.75), 'VENICE': (13.2, 8.2)}  # (ChfL, SR)

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True, choices=list(PAPER_EPOCHS))
ap.add_argument('--coeff', type=float, default=0.8, help='alpha: 0.8 = SR (paper), 0 = ChfL baseline')
ap.add_argument('--epochs', type=int, default=None, help='default: the paper/code setting')
ap.add_argument('--val_interval', type=int, default=None)
ap.add_argument('--ckpt_every', type=int, default=5, help='save a resume checkpoint every N epochs')
ap.add_argument('--max_hours', type=float, default=11.0, help='save and exit after this many hours')
ap.add_argument('--train_loader', choices=['auto', 'authors', 'disk'], default='auto',
                help='auto = disk for FDST (RAM), authors\' in-memory loaders otherwise')
ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', required=True, help='output folder (put it on Google Drive)')
args = ap.parse_args()

DS = args.dataset.upper()
EPOCHS = args.epochs or PAPER_EPOCHS[DS]
VAL_INTERVAL = args.val_interval or DEFAULT_VAL_INTERVAL[DS]
USE_DISK = args.train_loader == 'disk' or (args.train_loader == 'auto' and DS == 'FDST')
TAG = f'{DS}_alpha{args.coeff:g}_ep{EPOCHS}'
os.makedirs(args.out, exist_ok=True)
CKPT = os.path.join(args.out, f'{TAG}_resume.pth')
BEST = os.path.join(args.out, f'{TAG}_best.pth')
LOG_CSV = os.path.join(args.out, f'{TAG}_log.csv')
SUMMARY = os.path.join(args.out, f'{TAG}_summary.json')
T_START = time.time()

# ---- 1. small, documented adaptations of the authors' data pipeline -------------------------------
def capped_dataloader(*a, **k):
    """The authors hard-code num_workers=8 for disk loaders; Colab has about 2 CPUs."""
    if k.get('num_workers', 0) > args.workers:
        k['num_workers'] = args.workers
    return _TorchDataLoader(*a, **k)

trainer.DataLoader = capped_dataloader
_orig_parser = trainer.dataloader_parser

def patched_parser(params, dataset, *a, **k):
    params = copy.deepcopy(params)
    if params.get('datahandler') == 'comp':
        # test set: disk loader, identical to the authors' test.py (validated in stage 1)
        params['test_dl']['datahandler'] = 'h_img'
        if USE_DISK:
            td = params['train_dl']
            td['datahandler'] = {'estf_group': 'h_estf_group', 'img': 'h_img'}.get(td['datahandler'], td['datahandler'])
            aug = params['data_aug']['parameters']
            aug['attr'] = [{'I_V_RCrop': 'V_RCrop', 'I_V_RHFlip': 'V_RHFlip'}.get(x, x) for x in aug['attr']]
    return _orig_parser(params, dataset, *a, **k)

trainer.dataloader_parser = patched_parser


class Logger:
    """Replaces wandb: keeps the last values the trainer logs."""
    def __init__(self):
        self.last = {}

    def log(self, d, step=None):
        for key, v in d.items():
            try:
                self.last[key] = float(torch.as_tensor(v).detach().cpu())
            except Exception:
                self.last[key] = v


# ---- 2. build the authors' trainer ----------------------------------------------------------------
print(f'== {TAG} | train loader: {"disk (h_)" if USE_DISK else "authors in-memory"} | '
      f'val every {VAL_INTERVAL} epochs | max {args.max_hours} h this session', flush=True)
resume = torch.load(CKPT, map_location='cpu', weights_only=False) if os.path.exists(CKPT) else None
start_epoch = resume['epoch'] + 1 if resume else 0
seed = args.seed + start_epoch
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

logger = Logger()
t0 = time.time()
t = trainer.trainer_parser(DS, logger, coeff=args.coeff)
print(f'trainer ready in {time.time() - t0:.0f} s (includes computing the regulariser statistics)', flush=True)
t.train_epoch = EPOCHS

reg = getattr(t.lossfn, 'reg_loss', None)
if args.coeff == 0:
    t.lossfn = t.lossfn.main_loss          # 0 x regulariser: drop it, mathematically identical and faster
elif reg is not None and resume and 'boundary' in resume:
    reg.boundary = resume['boundary']      # epsilon* uses random crops: keep the value from the first session
boundary = reg.boundary if (reg is not None and args.coeff != 0) else None

history, best = [], {'mae': float('inf'), 'mse': None, 'epoch': None}
if resume:
    t.model.load_state_dict(resume['model'])
    t.optimizer.load_state_dict(resume['optimizer'])
    history, best = resume['history'], resume['best']
    print(f'resumed from epoch {resume["epoch"]} (best test MAE so far {best["mae"]:.3f} at epoch {best["epoch"]})', flush=True)
if start_epoch >= EPOCHS:
    print('training already finished'); sys.exit(0)


def save_resume(epoch):
    torch.save({'epoch': epoch, 'model': t.model.state_dict(), 'optimizer': t.optimizer.state_dict(),
                'history': history, 'best': best, 'boundary': boundary, 'args': vars(args)}, CKPT + '.tmp')
    os.replace(CKPT + '.tmp', CKPT)


def write_outputs(status):
    keys = sorted({k for r in history for k in r}, key=lambda k: ['epoch', 'train_loss', 'train_mae', 'train_mse',
                  'test_mae', 'test_mse', 'epoch_time_s'].index(k) if k in ['epoch', 'train_loss', 'train_mae',
                  'train_mse', 'test_mae', 'test_mse', 'epoch_time_s'] else 99)
    with open(LOG_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(history)
    vals = [r for r in history if 'test_mae' in r]
    summary = {'dataset': DS, 'alpha': args.coeff, 'epochs_planned': EPOCHS,
               'epochs_done': (history[-1]['epoch'] + 1) if history else 0, 'status': status,
               'best_test_mae': best['mae'], 'best_test_mse': best['mse'], 'best_epoch': best['epoch'],
               'last_test_mae': vals[-1]['test_mae'] if vals else None,
               'last_test_mse': vals[-1]['test_mse'] if vals else None,
               'paper_mae': PAPER_MAE[DS][1] if args.coeff > 0 else PAPER_MAE[DS][0],
               'train_loader': 'disk' if USE_DISK else 'authors',
               'epsilon_star': {str(k): v for k, v in boundary.items()} if boundary else None}
    with open(SUMMARY, 'w') as f:
        json.dump(summary, f, indent=1, default=float)


# ---- 3. training loop (same calls as the authors' Trainer.train, plus resume/time limit) ----------
status = 'running'
for epoch in range(start_epoch, EPOCHS):
    e0 = time.time()
    t.model.train()
    t.train_an_epoch(t.dataloaders['train'], t.lossfn, t.optimizer, epoch)
    row = {'epoch': epoch, 'train_loss': logger.last.get('loss'), 'train_mae': logger.last.get('train_mae'),
           'train_mse': logger.last.get('train_mse')}
    if (epoch + 1) % VAL_INTERVAL == 0 or epoch == EPOCHS - 1:
        t.model.eval()
        mae, mse = t.val_an_epoch(t.dataloaders['test'], epoch)
        row.update(test_mae=float(mae), test_mse=float(mse))
        if mae < best['mae']:
            best = {'mae': float(mae), 'mse': float(mse), 'epoch': epoch}
            torch.save({'state_dict': t.model.state_dict(), 'epoch': epoch}, BEST)
    row['epoch_time_s'] = round(time.time() - e0, 1)
    history.append(row)
    fmt = lambda v, n: 'n/a' if v is None else f'{v:.{n}f}'
    msg = f'epoch {epoch + 1}/{EPOCHS}  loss {fmt(row["train_loss"], 4)}  train MAE {fmt(row["train_mae"], 3)}  ({row["epoch_time_s"]:.0f} s)'
    if 'test_mae' in row:
        msg += f'  | test MAE {row["test_mae"]:.3f}  MSE {row["test_mse"]:.3f}  (best {best["mae"]:.3f} @ {best["epoch"] + 1})'
    print(msg, flush=True)

    out_of_time = (time.time() - T_START) / 3600 > args.max_hours
    if (epoch + 1) % args.ckpt_every == 0 or 'test_mae' in row or out_of_time or epoch == EPOCHS - 1:
        save_resume(epoch)
        write_outputs('finished' if epoch == EPOCHS - 1 else 'running')
    if out_of_time and epoch < EPOCHS - 1:
        status = 'paused'
        print(f'\nTime limit of {args.max_hours} h reached after epoch {epoch + 1}. Progress is saved on Drive; '
              f'run the same cell again (in a new session if needed) to continue.', flush=True)
        break
else:
    status = 'finished'

write_outputs(status)
print(f'\n{status.upper()}: best test MAE {best["mae"]:.3f} (MSE {best["mse"]}) at epoch '
      f'{None if best["epoch"] is None else best["epoch"] + 1}. Files in {args.out}', flush=True)
