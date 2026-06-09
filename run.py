#!/usr/bin/env python3
"""
run.py
------
Entry point for the Signature Verification application.

Subcommands
-----------
  train    – Train the Siamese network on the CEDAR dataset
  evaluate – Evaluate a saved model and print metrics
  predict  – Compare two signature images and print a verdict
  app      – Launch the interactive Streamlit web app

Usage examples
--------------
  python run.py train   --data CEDAR/CEDAR --epochs 10 --save model.pth
  python run.py evaluate --data CEDAR/CEDAR --model model.pth
  python run.py predict  --ref ref.png --test test.png --model model.pth
  python run.py app      --model model.pth
"""

import argparse
import sys, os
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from torch.utils.data import DataLoader, random_split

from src.dataset   import CEDARSiameseDataset
from src.model     import SiameseNetwork, ContrastiveLoss
from src.train     import train_model
from src.evaluate  import evaluate_model
from src.predict   import predict_signature, DEFAULT_THRESHOLD


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device


def load_model(model_path: str, device: torch.device) -> SiameseNetwork:
    model = SiameseNetwork().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Loaded model from {model_path}")
    return model


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> None:
    device = get_device()

    print(f"Loading dataset from: {args.data}")
    full_dataset = CEDARSiameseDataset(args.data, max_pairs_per_subject=args.max_pairs)
    train_size   = int(args.split * len(full_dataset))
    test_size    = len(full_dataset) - train_size
    train_ds, test_ds = random_split(full_dataset, [train_size, test_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=args.workers)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    print(f"Train pairs: {len(train_ds)} | Test pairs: {len(test_ds)}")

    model     = SiameseNetwork().to(device)
    criterion = ContrastiveLoss(margin=args.margin)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_model(model, train_loader, criterion, optimizer, device, epochs=args.epochs)

    results = evaluate_model(model, test_loader, device, results_path="results/train_results.json")
    best_threshold = results["threshold"]

    save_path = args.save
    torch.save(
        {"state_dict": model.state_dict(), "threshold": best_threshold},
        save_path,
    )
    print(f"\nModel saved to {save_path}")
    print(f"Best threshold (save this for inference): {best_threshold:.6f}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    device = get_device()

    checkpoint = torch.load(args.model, map_location=device)
    model      = SiameseNetwork().to(device)

    # Support both raw state-dict saves and checkpoint dicts
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
        saved_threshold = checkpoint.get("threshold")
    else:
        model.load_state_dict(checkpoint)
        saved_threshold = None

    dataset     = CEDARSiameseDataset(args.data)
    _, test_ds  = random_split(dataset, [int(args.split * len(dataset)), len(dataset) - int(args.split * len(dataset))])
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    evaluate_model(model, test_loader, device, threshold=saved_threshold, results_path=args.results)


def cmd_predict(args: argparse.Namespace) -> None:
    device = get_device()

    checkpoint = torch.load(args.model, map_location=device)
    model      = SiameseNetwork().to(device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
        threshold = checkpoint.get("threshold", args.threshold)
    else:
        model.load_state_dict(checkpoint)
        threshold = args.threshold

    result = predict_signature(model, args.ref, args.test, device, threshold=threshold)
    sys.exit(0 if result["is_genuine"] else 1)


def cmd_app(args: argparse.Namespace) -> None:
    """Launch the Streamlit web application."""
    import subprocess, os

    app_path = os.path.join(os.path.dirname(__file__), "app.py")
    cmd = [
        sys.executable, "-m", "streamlit", "run", app_path,
        "--",
        "--model", args.model,
        "--threshold", str(args.threshold),
    ]
    print("Starting Streamlit app …")
    subprocess.run(cmd)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Signature Verification — Siamese Network (CEDAR dataset)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- train ----
    p_train = sub.add_parser("train", help="Train the model")
    p_train.add_argument("--data",       required=True,            help="Path to CEDAR dataset root (contains subject folders)")
    p_train.add_argument("--save",       default="model.pth",      help="Output model path")
    p_train.add_argument("--epochs",     type=int,   default=10)
    p_train.add_argument("--batch-size", type=int,   default=16)
    p_train.add_argument("--lr",         type=float, default=5e-4)
    p_train.add_argument("--margin",     type=float, default=2.0,  help="Contrastive loss margin")
    p_train.add_argument("--split",      type=float, default=0.8,  help="Train fraction (0–1)")
    p_train.add_argument("--workers",    type=int,   default=0,    help="DataLoader workers")
    p_train.add_argument("--max-pairs", type=int, default=None,    help="Max pairs per subject (None = all)")

    # ---- evaluate ----
    p_eval = sub.add_parser("evaluate", help="Evaluate a saved model")
    p_eval.add_argument("--data",       required=True)
    p_eval.add_argument("--model",      required=True,             help="Path to saved model (.pth)")
    p_eval.add_argument("--batch-size", type=int,   default=16)
    p_eval.add_argument("--split",      type=float, default=0.8)
    p_eval.add_argument("--workers",    type=int,   default=0)
    p_eval.add_argument("--results", default="eval_results.json", help="Where to save evaluation metrics")

    # ---- predict ----
    p_pred = sub.add_parser("predict", help="Compare two signatures")
    p_pred.add_argument("--ref",       required=True,              help="Reference (genuine) signature image")
    p_pred.add_argument("--test",      required=True,              help="Test signature image")
    p_pred.add_argument("--model",     required=True,              help="Path to saved model (.pth)")
    p_pred.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)

    # ---- app ----
    p_app = sub.add_parser("app", help="Launch the Streamlit web UI")
    p_app.add_argument("--model",     required=True,               help="Path to saved model (.pth)")
    p_app.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)

    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()

    dispatch = {
        "train":    cmd_train,
        "evaluate": cmd_evaluate,
        "predict":  cmd_predict,
        "app":      cmd_app,
    }
    dispatch[args.command](args)
