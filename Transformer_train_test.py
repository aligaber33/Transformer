import os
import pandas as pd
from tokenizers import ByteLevelBPETokenizer
import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from Transformer import Transformer
from Transformer_preprocess import TranslationData, tokenizer


# ============================================================
# LEARNING RATE SCHEDULE
# ============================================================

def lr_lambda(step, d_model=512, warmup_steps=4000):
    return (d_model ** -0.5) * min(
        (step + 1) ** -0.5,
        (step + 1) * (warmup_steps ** -1.5)
    )


# ============================================================
# GRADIENT NORM
# ============================================================

def get_gradient_norm(model):
    total_norm = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            param_norm = parameter.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5


# ============================================================
# VALIDATION (FP32)
# ============================================================

def validate(model, criterion, dataloader, device, pad_token_id):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for src, tgt in dataloader:
            src = src.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)

            tgt_input = tgt[:, :-1]
            tgt_expected = tgt[:, 1:]

            outputs = model(src, tgt_input)
            outputs = outputs.reshape(-1, outputs.shape[-1])
            tgt_expected_flat = tgt_expected.reshape(-1)

            loss = criterion(outputs, tgt_expected_flat)

            num_tokens = (tgt_expected_flat != pad_token_id).sum().item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    return total_loss / max(total_tokens, 1)


# ============================================================
# SAFE CHECKPOINT SAVE
# ============================================================

def save_checkpoint(checkpoint, path):
    temp_path = path + ".tmp"
    try:
        torch.save(checkpoint, temp_path)
        if not os.path.exists(temp_path):
            raise RuntimeError("Temporary checkpoint was not created.")

        file_size = os.path.getsize(temp_path)
        if file_size == 0:
            raise RuntimeError("Temporary checkpoint is empty.")

        os.replace(temp_path, path)
        print(f"  Checkpoint saved ({file_size / 1024 / 1024:.2f} MB)")
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    vocab_size = 32000
    d_model = 512
    num_head = 8
    num_layers = 6
    d_ff = 2048
    max_seq_len = 128
    dropout = 0.1

    learning_rate =1 * 1e2
    warmup_steps = 4000

    batch_size = 32
    Epochs = 110

    # Paths
    data_path = (
        r"D:\datasets\wmt14_translate_de-en_train.csv"
        r"\wmt14_translate_de-en_train.csv"
    )
    temp_path = r"D:\datasets\tokenizer_data\temp.txt"
    checkpoint_dir = r"D:\Weights"
    checkpoint_path = os.path.join(
        checkpoint_dir, "transformer_enhanced_checkpoint.pth"
    )
    best_model_path = os.path.join(
        checkpoint_dir, "transformer_enhanced_best.pth"
    )
    log_dir = r"runs/transformer_en_de_Final"

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n" + "=" * 60)
    print("TRANSFORMER TRAINING (FULL PRECISION FP32)")
    print("=" * 60)
    print(f"\nUsing device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load Data
    print("\nLoading data...")
    data = pd.read_csv(data_path, engine="python")
    data = data[:int(len(data) * 0.25)]
    print(f"Loaded {len(data)} samples")

    # Tokenizer
    print("\nLoading tokenizer...")
    token_dir = "token_data"
    vocab_path = os.path.join(token_dir, "vocab.json")
    merges_path = os.path.join(token_dir, "merges.txt")

    if os.path.exists(vocab_path) and os.path.exists(merges_path):
        Tokenizer = ByteLevelBPETokenizer.from_file(vocab_path, merges_path)
        print("Loaded existing tokenizer")
    else:
        print("Training new tokenizer...")
        Tokenizer = tokenizer(data, temp_path,vocab_size=vocab_size)
        print("Tokenizer created")

    PAD_ID = Tokenizer.token_to_id("<PAD>")
    BOS_ID = Tokenizer.token_to_id("<STS>")
    EOS_ID = Tokenizer.token_to_id("<EOS>")

    # Model
    print("\nInitializing model...")
    model = Transformer(
        src_vocabs=vocab_size,
        tgt_vocabs=vocab_size,
        d_model=d_model,
        num_head=num_head,
        num_layers=num_layers,
        max_seq_len=max_seq_len,
        d_ff=d_ff,
        dropout=dropout,
        pad_token_id=PAD_ID
    )
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Dataset & Dataloaders
    print("\nCreating dataset...")
    dataset = TranslationData(
        data, Tokenizer, max_seq_len, EOS_ID, BOS_ID, PAD_ID, vocab_size
    )

    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=2,
        persistent_workers=True
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=2,
        persistent_workers=True
    )
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # Loss, Optimizer, Scheduler
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=0.1)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate ,
        betas=(0.9, 0.98),
        eps=1e-9
    )
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: lr_lambda(
            step, d_model=d_model, warmup_steps=warmup_steps
        )
    )

    # Checkpoint restoration
    start_epoch = 0
    best_val_loss = float("inf")

    if os.path.exists(checkpoint_path):
        print("\nLoading checkpoint...")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if "scheduler_state_dict" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            start_epoch = checkpoint["epoch"]
            best_val_loss = checkpoint.get("best_val_loss", float("inf"))
            print(f"Resuming from epoch {start_epoch}")
            print(f"Previous validation loss: {checkpoint.get('val_loss', 'N/A')}")
        except Exception as e:
            print("\n CHECKPOINT COULD NOT BE LOADED")
            print(e)
            raise
    else:
        print("\nNo checkpoint found. Starting training from scratch.")

    writer = SummaryWriter(log_dir)

    # ========================================================
    # TRAINING LOOP (FP32)
    # ========================================================
    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)

    try:
        for epoch in range(start_epoch, Epochs):
            model.train()
            epoch_train_loss = 0.0
            epoch_num_tokens = 0

            for batch_idx, (src, tgt) in enumerate(train_dataloader):
                src = src.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)

                tgt_input = tgt[:, :-1]
                tgt_expected = tgt[:, 1:]

                optimizer.zero_grad(set_to_none=True)

                # Forward pass (FP32)
                outputs = model(src, tgt_input)
                outputs = outputs.reshape(-1, outputs.shape[-1])
                tgt_expected_flat = tgt_expected.reshape(-1)

                loss = criterion(outputs, tgt_expected_flat)

                # Backward pass
                loss.backward()

                # Gradient clipping
                #torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                grad_norm = get_gradient_norm(model)

                # Optimization step
                optimizer.step()
                scheduler.step()

                global_step = epoch * len(train_dataloader) + batch_idx

                # Metrics
                num_tokens = (tgt_expected_flat != PAD_ID).sum().item()
                epoch_train_loss += loss.item() * num_tokens
                epoch_num_tokens += num_tokens

                writer.add_scalar("Loss/train_batch", loss.item(), global_step)
                writer.add_scalar("Gradient_Norm", grad_norm, global_step)
                writer.add_scalar("Learning_Rate", optimizer.param_groups[0]["lr"], global_step)

                if not torch.isfinite(loss):
                    raise ValueError(
                        f"NaN/Inf loss detected at epoch {epoch}, batch {batch_idx}"
                    )

                if batch_idx % 100 == 0:
                    avg_loss = epoch_train_loss / max(epoch_num_tokens, 1)
                    print(
                        f"Epoch [{epoch + 1}/{Epochs}] | "
                        f"Batch [{batch_idx}/{len(train_dataloader)}] | "
                        f"Loss: {loss.item():.4f} | "
                        f"Avg Loss: {avg_loss:.4f} | "
                        f"Grad: {grad_norm:.6f} | "
                        f"LR: {optimizer.param_groups[0]['lr']:.2e}"
                    )

            # Epoch Validation & Checkpointing
            avg_train_loss = epoch_train_loss / max(epoch_num_tokens, 1)
            writer.add_scalar("Loss/train_epoch", avg_train_loss, epoch)

            print(f"\nEpoch {epoch + 1} - Running validation...")
            val_loss = validate(model, criterion, val_dataloader, device, PAD_ID)
            writer.add_scalar("Loss/validation", val_loss, epoch)

            print(f"Train Loss: {avg_train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")

            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "train_loss": avg_train_loss,
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
            }
            save_checkpoint(checkpoint, checkpoint_path)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint["best_val_loss"] = best_val_loss
                save_checkpoint(checkpoint, best_model_path)
                print(f"  Best model saved! (Val Loss: {val_loss:.4f})")

            print()

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user!")
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
        }
        save_checkpoint(checkpoint, checkpoint_path)
        print(f"Checkpoint saved to {checkpoint_path}")

    finally:
        writer.close()
        print("\nTraining stopped.")
        print(f"Best validation loss: {best_val_loss:.4f}")
