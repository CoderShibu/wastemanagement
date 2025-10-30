"""
Optimized YOLO training script for waste detection
"""
import os
import torch
import wandb
from pathlib import Path
from yolo_config import YOLOConfig
import numpy as np
from tqdm import tqdm

def init_wandb(config):
    """Initialize Weights & Biases tracking"""
    wandb.init(
        project="waste-detection-optimized",
        config={
            "model_type": config.model_type,
            "img_size": config.img_size,
            "batch_size": config.batch_size,
            "epochs": config.epochs,
            "learning_rate": config.lr0,
            """
            Optimized YOLO training script for waste detection
            """
            import os
            import random
            import numpy as np
            import torch
            import torch.nn as nn
            import wandb
            from pathlib import Path
            from tqdm import tqdm
            from yolo_config import YOLOConfig


            # Note: ultralytics is imported in main() to avoid hard dependency at module import time.


            def init_wandb(config):
                """Initialize Weights & Biases tracking"""
                wandb.init(
                    project="waste-detection-optimized",
                    config={
                        "model_type": config.model_type,
                        "img_size": config.img_size,
                        "batch_size": config.batch_size,
                        "epochs": config.epochs,
                        "learning_rate": config.lr0,
                        "momentum": config.momentum,
                        "weight_decay": config.weight_decay,
                    },
                )


            def setup_optimizer(model, config):
                """Setup optimizer with parameter groups."""
                pg0, pg1, pg2 = [], [], []  # parameter groups: decay, no decay, bias
                bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm)

                for m in model.modules():
                    if hasattr(m, 'bias') and isinstance(getattr(m, 'bias'), torch.nn.Parameter):
                        pg2.extend([m.bias])
                    if isinstance(m, bn_types):
                        if hasattr(m, 'weight'):
                            pg1.extend([m.weight])
                    elif hasattr(m, 'weight') and isinstance(getattr(m, 'weight'), torch.nn.Parameter):
                        pg0.extend([m.weight])

                if not (pg0 or pg1 or pg2):
                    params = [p for p in model.parameters() if p.requires_grad]
                    return torch.optim.SGD(params, lr=config.lr0, momentum=config.momentum)

                # default to SGD with nesterov as a robust choice
                base_params = pg2 if pg2 else (pg0 + pg1)
                optimizer = torch.optim.SGD(base_params, lr=config.lr0, momentum=config.momentum, nesterov=True)
                if pg0:
                    optimizer.add_param_group({'params': pg0, 'weight_decay': config.weight_decay})
                if pg1:
                    optimizer.add_param_group({'params': pg1, 'weight_decay': 0.0})

                return optimizer


            def train_one_epoch(model, dataloader, optimizer, device, epoch, config, scheduler=None, scaler=None):
                """Train one epoch with a safe, minimal loop."""
                model.train()
                pbar = tqdm(dataloader, desc=f'Epoch [{epoch}/{config.epochs}]', bar_format='{l_bar}{bar:10}{r_bar}')
                mloss = np.zeros(3, dtype=float)

                for i, batch in enumerate(pbar):
                    imgs = batch['images'].to(device)
                    targets = [{k: v.to(device) for k, v in t.items()} for t in batch['targets']]

                    with torch.cuda.amp.autocast(enabled=config.amp):
                        preds = model(imgs)
                        if hasattr(model, 'compute_loss'):
                            loss_dict = model.compute_loss(batch, preds)
                            loss = loss_dict.get('total_loss') or loss_dict.get('loss')
                        else:
                            # fallback
                            loss = preds.get('loss') if isinstance(preds, dict) else torch.tensor(0.0, device=device)

                    if loss is None:
                        raise RuntimeError('Could not compute loss. Ensure model provides compute_loss or returns loss in forward pass')

                    optimizer.zero_grad()
                    if config.amp and scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        optimizer.step()

                    if scheduler is not None:
                        try:
                            scheduler.step()
                        except Exception:
                            pass

                    lval = loss.detach().cpu().item() if isinstance(loss, torch.Tensor) else float(loss)
                    mloss = (mloss * i + np.array([lval, 0.0, 0.0])) / (i + 1)

                    mem = f"GPU" if torch.cuda.is_available() else "CPU"
                    pbar.set_description(f'Epoch [{epoch}/{config.epochs}] loss: {mloss[0]:.4f} {mem}')

                    if i % 100 == 0:
                        wandb.log({'train/loss': mloss[0], 'train/lr': optimizer.param_groups[0]['lr'], 'epoch': epoch})

                return mloss


            def validate(model, dataloader, device, config):
                """Run validation and return (mAP, precision, recall)."""
                model.eval()
                stats = []

                with torch.no_grad():
                    for batch in tqdm(dataloader, desc='Validating'):
                        imgs = batch['images'].to(device)
                        targets = [{k: v.to(device) for k, v in t.items()} for t in batch['targets']]

                        preds = model(imgs)
                        if hasattr(model, 'compute_metrics'):
                            batch_stats = model.compute_metrics(preds, targets)
                        else:
                            batch_stats = {'map': 0.0, 'precision': 0.0, 'recall': 0.0}
                        stats.append(batch_stats)

                if not stats:
                    return 0.0, 0.0, 0.0

                agg = {k: float(np.mean([s.get(k, 0.0) for s in stats])) for k in stats[0].keys()}
                print(f"\nValidation Results: mAP={agg.get('map', 0.0):.4f} P={agg.get('precision', 0.0):.4f} R={agg.get('recall', 0.0):.4f}")
                return agg.get('map', 0.0), agg.get('precision', 0.0), agg.get('recall', 0.0)


            def main():
                config = YOLOConfig()
                init_wandb(config)

                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                print(f"Using device: {device}")

                try:
                    from ultralytics import YOLO
                except Exception as e:
                    raise RuntimeError('ultralytics package is required to run training. Please install it.') from e

                # load model
                if config.weights and os.path.exists(config.weights):
                    print(f"Loading weights from {config.weights}")
                    model = YOLO(config.weights)
                else:
                    print(f"Initializing model {config.model_type}")
                    model = YOLO(config.model_type)

                model = model.to(device)

                # try to get dataloaders from the model
                train_loader = getattr(model, 'train_loader', None)
                val_loader = getattr(model, 'val_loader', None)

                if train_loader is None or val_loader is None:
                    try:
                        model.dataloader(config.data)
                        train_loader = getattr(model, 'train_loader', None)
                        val_loader = getattr(model, 'val_loader', None)
                    except Exception:
                        pass

                if train_loader is None or val_loader is None:
                    raise RuntimeError('Could not obtain train/val dataloaders from model. Attach dataloaders to model.train_loader / model.val_loader')

                optimizer = setup_optimizer(model.model if hasattr(model, 'model') else model, config)

                try:
                    steps_per_epoch = len(train_loader)
                except Exception:
                    steps_per_epoch = None

                try:
                    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config.lr0, epochs=config.epochs, steps_per_epoch=steps_per_epoch or 1, pct_start=0.1, anneal_strategy='cos')
                except Exception:
                    scheduler = None

                scaler = torch.cuda.amp.GradScaler(enabled=config.amp) if config.amp else None

                best_map = 0.0
                for epoch in range(config.epochs):
                    mloss = train_one_epoch(model, train_loader, optimizer, device, epoch, config, scheduler, scaler)

                    if epoch % 5 == 0:
                        results = validate(model, val_loader, device, config)
                        wandb.log({'val/mAP': results[0], 'val/precision': results[1], 'val/recall': results[2], 'epoch': epoch})

                        if results[0] > best_map:
                            best_map = results[0]
                            save_dir = Path(config.project) / config.name
                            save_dir.mkdir(parents=True, exist_ok=True)
                            save_path = save_dir / 'best.pt'
                            try:
                                torch.save(model.model.state_dict() if hasattr(model, 'model') else model.state_dict(), str(save_path))
                                print(f"Saved best model to {save_path}")
                            except Exception as e:
                                print(f"Failed to save model: {e}")

                wandb.finish()
                print('Training finished')


            if __name__ == '__main__':
                main()
            # Log validation results
            wandb.log({
                'val/mAP': results[0],
                'val/precision': results[1],
                'val/recall': results[2],
                'epoch': epoch
            })
            
            # Save best model
            if results[0] > best_map:
                best_map = results[0]
                torch.save(model.state_dict(), 'best.pt')
    
    wandb.finish()

if __name__ == "__main__":
    main()