import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import AssociativeRecallDataset
from src.model import AssociativeRecallTransformer
from pathlib import Path


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for tokens, targets in loader:
        tokens = tokens.to(device).long()
        targets = targets.to(device).long()

        with torch.set_grad_enabled(training):
            logits = model(tokens)

            last_logits = logits[:, -1, :]

            loss = F.cross_entropy(last_logits, targets)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (
            last_logits.argmax(dim=-1) == targets
        ).sum().item()
        total_examples += batch_size

    return (
        total_loss / total_examples,
        total_correct / total_examples,
    )


def main(args):
    if min(args.n_train, args.n_val, args.n_test, args.epochs, args.batch_size) <= 0:
        raise ValueError("Dataset sizes, epochs and batch size must be positive.")
    best_val_acc = -1.0
    best_val_loss = float("inf")
    save_dir = Path(args.output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = save_dir / f"model_{args.num_layers}layers.pt"
    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    vocab_size = args.n_keys + args.n_values
    seq_len = 2 * args.n_pairs + 1

    train_dataset = AssociativeRecallDataset(
        n_examples=args.n_train,
        n_keys=args.n_keys,
        n_values=args.n_values,
        n_pairs=args.n_pairs,
        seed=args.seed,
    )

    val_dataset = AssociativeRecallDataset(
        n_examples=args.n_val,
        n_keys=args.n_keys,
        n_values=args.n_values,
        n_pairs=args.n_pairs,
        seed=args.seed + args.n_train,
    )

    test_dataset = AssociativeRecallDataset(
        n_examples=args.n_test,
        n_keys=args.n_keys,
        n_values=args.n_values,
        n_pairs=args.n_pairs,
        seed=args.seed + args.n_train + args.n_val,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size
    )

    model = AssociativeRecallTransformer(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr
    )

    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(1, args.epochs + 1):
        run_epoch(model, train_loader, device, optimizer)
        train_loss, train_acc = run_epoch(model, train_loader, device)
        val_loss, val_acc = run_epoch(model, val_loader, device)
        if val_acc > best_val_acc or (
            val_acc == best_val_acc and val_loss < best_val_loss
        ):
            best_val_acc = val_acc
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved model to {checkpoint_path}")

        print(
            f"Epoch {epoch:03d} | "
            f"train loss {train_loss:.4f} | "
            f"train acc {train_acc:.2%} | "
            f"val loss {val_loss:.4f} | "
            f"val acc {val_acc:.2%}"
        )

    # Evaluate the held-out test set only after checkpoint selection.
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    test_loss, test_acc = run_epoch(model, test_loader, device)
    print(f"Final test loss {test_loss:.4f} | test acc {test_acc:.2%}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--n-keys", type=int, default=32)
    parser.add_argument("--n-values", type=int, default=32)
    parser.add_argument("--n-pairs", type=int, default=4)
    parser.add_argument("--n-train", type=int, default=10000)
    parser.add_argument("--n-val", type=int, default=2000)
    parser.add_argument("--n-test", type=int, default=2000)
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)

    main(parser.parse_args())
