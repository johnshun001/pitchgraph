"""Train and evaluate the SoccerTrack v2 causal ghost estimator.

Examples::

    python -m pitchgraph.scripts.ghost_pipeline validate
    python -m pitchgraph.scripts.ghost_pipeline train --epochs 20 --device mps
    python -m pitchgraph.scripts.ghost_pipeline evaluate data/ml/ghost_imputer_v2.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from ..ingest.soccertrack_v2 import (
    TrackingHalf, list_matches, load_events, load_half, release_split, validate_release,
)
from ..ml.ghost_data import (
    build_ball_proxy, camera_features, corrupt_observations,
    simulate_projective_viewport,
)
from ..ml.ghost_eval import baseline_rollouts, hidden_metrics, identity_metrics, release_gate
from ..ml.ghost_model import CausalGhostModel

DEFAULT_ROOT = Path("data/soccertrack_v2")
DEFAULT_CHECKPOINT = Path("data/ml/ghost_imputer_v2.pt")
DEFAULT_OUTPUT = Path("output/ghost-imputer-v2")


@dataclass(frozen=True)
class M3Profile:
    state_hz: float = 10.0
    detector_hz_preview: float = 2.5
    detector_hz_quality: float = 5.0
    video_proxy_height: int = 720
    device: str = "mps"
    minimum_free_disk_gb: float = 20.0


def _manifest_sha(root: Path) -> str | None:
    path = root / "manifest.json"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _source_revision() -> str:
    """Content revision for the causal pipeline when no Git revision exists."""
    package = Path(__file__).resolve().parents[1]
    paths = (
        package / "ingest" / "soccertrack_v2.py",
        package / "ml" / "ghost_data.py",
        package / "ml" / "ghost_estimator.py",
        package / "ml" / "ghost_eval.py",
        package / "ml" / "ghost_model.py",
        package / "ml" / "slot_association.py",
        Path(__file__).resolve(),
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(package)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return f"sha256:{digest.hexdigest()}"


def _cache_path(root: Path, match_id: str, half: int, fps: float) -> Path:
    return root / "cache" / f"v2_{match_id}_{half}_{fps:g}hz.npz"


def load_cached_half(root: Path, match_id: str, half: int, fps: float = 10.0) -> TrackingHalf:
    path = _cache_path(root, match_id, half, fps)
    if not path.exists():
        item = load_half(root, match_id, half, fps_out=fps)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            positions=item.positions, active=item.active, player_ids=item.player_ids,
            teams=item.teams, roles=item.roles, times_s=item.times_s,
        )
        return item
    raw = np.load(path, allow_pickle=True)
    times_s = raw["times_s"]
    events = tuple(
        event for event in load_events(root, match_id, half)
        if event.time_s <= float(times_s[-1]) + 1.0
    )
    return TrackingHalf(
        match_id=match_id, half=half, fps=fps,
        positions=raw["positions"], active=raw["active"],
        player_ids=raw["player_ids"], teams=raw["teams"],
        roles=raw["roles"], times_s=times_s, events=events,
    )


def training_arrays(
    half: TrackingHalf,
    seed: int,
    ball_holdout_stride: int | None = None,
) -> dict[str, np.ndarray]:
    ball = build_ball_proxy(half)
    visible_players, camera_states = simulate_projective_viewport(half, ball, seed=seed)
    player_obs = corrupt_observations(half.positions, visible_players, seed=seed + 1009)
    T = len(half.times_s)
    truth = np.full((T, 23, 2), np.nan, dtype=np.float32)
    truth[:, :22] = half.positions
    truth[:, 22] = ball.positions
    observations = np.full_like(truth, np.nan)
    observations[:, :22] = player_obs
    # Only strong event anchors correct the runtime ball filter.
    ball_seen = ball.confidence >= 0.7
    ball_holdout = np.zeros(T, dtype=bool)
    if ball_holdout_stride:
        anchors = np.where(ball_seen)[0]
        ball_holdout[anchors[::ball_holdout_stride]] = True
        ball_seen = ball_seen & ~ball_holdout
    observations[ball_seen, 22] = ball.positions[ball_seen]
    visible = np.zeros((T, 23), dtype=bool)
    visible[:, :22] = visible_players
    visible[:, 22] = ball_seen
    active = np.ones((T, 23), dtype=bool)
    active[:, :22] = half.active
    roles = np.zeros((T, 23), dtype=np.int64)
    roles[:, :22] = half.roles
    roles[:, 22] = 2
    confidence = np.zeros((T, 23), dtype=np.float32)
    confidence[:, 22] = ball.confidence
    weight = np.ones((T, 23), dtype=np.float32)
    weight[:, 22] = ball.confidence
    return {
        "truth": truth,
        "observations": observations,
        "visible": visible,
        "active": active,
        "team": np.concatenate([half.teams, np.array([2], dtype=np.int8)]),
        "role": roles,
        "ball_confidence": confidence,
        "truth_weight": weight,
        "camera": camera_features(camera_states, half.pitch_width_yd, half.pitch_length_yd),
        "ball_holdout": ball_holdout,
    }


def _tensor_window(arrays: dict[str, np.ndarray], start: int, length: int, device: torch.device) -> dict:
    temporal = {"truth", "observations", "visible", "active", "role", "ball_confidence", "truth_weight", "camera"}
    result = {}
    for key, value in arrays.items():
        if key == "ball_holdout":
            continue
        part = value[start:start + length] if key in temporal else value
        if key in {"visible", "active"}:
            result[key] = torch.as_tensor(part, dtype=torch.bool, device=device)
        elif key in {"team", "role"}:
            result[key] = torch.as_tensor(part, dtype=torch.long, device=device)
        else:
            result[key] = torch.as_tensor(part, dtype=torch.float, device=device)
    return result


def train(
    root: Path = DEFAULT_ROOT,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    output: Path = DEFAULT_OUTPUT,
    epochs: int = 20,
    windows_per_epoch: int = 160,
    device: str = "mps",
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    matches = list_matches(root)
    split = release_split(matches)
    train_halves = [load_cached_half(root, match, half) for match in split["train"] for half in (1, 2)]
    prepared = [training_arrays(item, seed + i * 17) for i, item in enumerate(train_halves)]
    model_config = {
        "fps": 10.0,
        "pitch_width_yd": train_halves[0].pitch_width_yd,
        "pitch_length_yd": train_halves[0].pitch_length_yd,
    }
    model = CausalGhostModel(**model_config).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        totals = []
        started = time.perf_counter()
        scheduled_drop = 0.02 + 0.10 * (epoch - 1) / max(epochs - 1, 1)
        for _ in range(windows_per_epoch):
            arrays = prepared[int(rng.integers(len(prepared)))]
            seconds = float(rng.uniform(5, 20))
            length = min(int(seconds * 10), len(arrays["truth"]))
            start = int(rng.integers(max(1, len(arrays["truth"]) - length + 1)))
            warmup = 20 if start >= 20 and rng.random() < 0.5 else 0
            start -= warmup
            length = min(length + warmup, len(arrays["truth"]) - start)
            batch = _tensor_window(arrays, start, length, dev)
            if warmup:
                batch["truth_weight"][:warmup] = 0.0
            extra_hidden = (
                torch.rand(batch["visible"].shape, device=dev) < scheduled_drop
            ) & batch["visible"]
            batch["visible"] = batch["visible"] & ~extra_hidden
            batch["observations"] = batch["observations"].masked_fill(
                extra_hidden[:, :, None], float("nan")
            )
            optimizer.zero_grad(set_to_none=True)
            result = model(**batch)
            loss = result.losses["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            totals.append(float(loss.detach()))
        scheduler.step()
        row = {
            "epoch": epoch,
            "loss": round(float(np.mean(totals)), 6),
            "seconds": round(time.perf_counter() - started, 2),
            "lr": scheduler.get_last_lr()[0],
            "scheduled_observation_drop": round(scheduled_drop, 4),
        }
        history.append(row)
        print(json.dumps(row))

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model_version = f"ghost-v2-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-s{seed}"
    payload = {
        "schema": "pitchgraph.causal_ghost_checkpoint.v1",
        "model_version": model_version,
        "model_config": model_config,
        "state_dict": model.state_dict(),
        "source_manifest_sha256": _manifest_sha(root),
        "source_revision": _source_revision(),
        "split": split,
        "training": {
            "seed": seed, "epochs": epochs, "windows_per_epoch": windows_per_epoch,
            "optimizer": "AdamW", "learning_rate": 1.5e-3,
        },
        "m3_profile": asdict(M3Profile()),
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "torch": torch.__version__,
            "device": str(dev),
        },
        "history": history,
    }
    torch.save(payload, checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{model_version}_training.json").write_text(
        json.dumps({k: v for k, v in payload.items() if k not in {"state_dict"}}, indent=2) + "\n"
    )
    return {"checkpoint": str(checkpoint), "model_version": model_version, "history": history}


def evaluate(
    checkpoint: Path,
    root: Path = DEFAULT_ROOT,
    output: Path = DEFAULT_OUTPUT,
    device: str = "cpu",
    partition: str = "test",
    max_seconds_per_half: float | None = None,
) -> dict:
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    model = CausalGhostModel(**ck["model_config"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    split = ck.get("split", release_split(list_matches(root)))
    reports = []
    for match_id in split[partition]:
        for half_number in (1, 2):
            half = load_cached_half(root, match_id, half_number)
            arrays = training_arrays(
                half, seed=hash((match_id, half_number)) & 0xFFFF,
                ball_holdout_stride=5,
            )
            if max_seconds_per_half:
                cap = int(max_seconds_per_half * half.fps)
                for key in ("truth", "observations", "visible", "active", "role", "ball_confidence", "truth_weight", "camera", "ball_holdout"):
                    arrays[key] = arrays[key][:cap]
            batch = _tensor_window(arrays, 0, len(arrays["truth"]), torch.device(device))
            started = time.perf_counter()
            with torch.no_grad():
                result = model(**batch)
            runtime = time.perf_counter() - started
            prediction = result.positions.cpu().numpy()
            log_std = result.log_std.cpu().numpy()
            truth, visible, active = arrays["truth"], arrays["visible"], arrays["active"]
            model_metrics = hidden_metrics(
                prediction[:, :22], truth[:, :22], visible[:, :22], active[:, :22], half.fps,
                half.pitch_width_yd, half.pitch_length_yd, log_std[:, :22],
            )
            baselines = baseline_rollouts(
                arrays["observations"], visible, active, half.fps,
                model.initial_positions().detach().cpu().numpy(),
            )
            baseline_metrics = {
                name: hidden_metrics(
                    values[:, :22], truth[:, :22], visible[:, :22], active[:, :22], half.fps,
                    half.pitch_width_yd, half.pitch_length_yd,
                )
                for name, values in baselines.items()
            }
            ball_holdout = arrays["ball_holdout"] & np.isfinite(truth[:, 22]).all(axis=1)
            ball_error = np.linalg.norm(prediction[:, 22] - np.nan_to_num(truth[:, 22]), axis=1)
            ball_metrics = {
                "label": "event-derived proxy holdout; not continuous ball ground truth",
                "held_out_event_anchors": int(ball_holdout.sum()),
                "proxy_anchor_mae_yd": (
                    round(float(ball_error[ball_holdout].mean()), 4) if ball_holdout.any() else None
                ),
            }
            reports.append(
                {
                    "match_id": match_id, "half": half_number,
                    "model": model_metrics, "baselines": baseline_metrics,
                    "ball_proxy": ball_metrics,
                    "identity": identity_metrics(
                        truth[:, :22], visible[:, :22], half.teams,
                        prior=model.initial_positions().detach().cpu().numpy()[:22],
                        seed=hash((match_id, half_number, "identity")) & 0xFFFF,
                    ),
                    "runtime": {
                        "frames": len(truth), "seconds": round(runtime, 3),
                        "state_updates_per_second": round(len(truth) / max(runtime, 1e-9), 2),
                    },
                }
            )
    def aggregate_blocks(blocks: list[dict]) -> dict:
        total = sum(block["hidden_frames"] for block in blocks)
        overall = sum(
            (block["hidden_ade_yd"] or 0) * block["hidden_frames"] for block in blocks
        ) / max(total, 1)
        labels = blocks[0]["by_age"].keys() if blocks else []
        by_age = {}
        for label in labels:
            count = sum(block["by_age"][label]["n"] for block in blocks)
            value = sum(
                (block["by_age"][label]["ade_yd"] or 0) * block["by_age"][label]["n"]
                for block in blocks
            ) / max(count, 1)
            by_age[label] = {"ade_yd": round(value, 4) if count else None, "n": count}
        aggregate = {
            "hidden_ade_yd": round(overall, 4) if total else None,
            "hidden_frames": total,
            "by_age": by_age,
            "boundary_violation_pct": max(
                (block["boundary_violation_pct"] for block in blocks), default=0.0
            ),
        }
        for metric in (
            "reappearance_fde_yd", "mean_jerk_yd_s3", "uncertainty_95_coverage_pct",
        ):
            values = [block[metric] for block in blocks if block.get(metric) is not None]
            aggregate[metric] = round(float(np.mean(values)), 4) if values else None
        return aggregate

    identity_total = sum(row["identity"]["assigned_detections"] for row in reports)
    identity_opportunities = sum(row["identity"]["continuity_opportunities"] for row in reports)
    identity_switches = sum(row["identity"]["id_switches"] for row in reports)
    runtime_frames = sum(row["runtime"]["frames"] for row in reports)
    runtime_seconds = sum(row["runtime"]["seconds"] for row in reports)
    ball_anchors = sum(row["ball_proxy"]["held_out_event_anchors"] for row in reports)
    ball_weighted_error = sum(
        (row["ball_proxy"]["proxy_anchor_mae_yd"] or 0)
        * row["ball_proxy"]["held_out_event_anchors"]
        for row in reports
    )

    aggregate = {
        "model": aggregate_blocks([row["model"] for row in reports]),
        "baselines": {
            name: aggregate_blocks([row["baselines"][name] for row in reports])
            for name in (reports[0]["baselines"].keys() if reports else [])
        },
        "identity": {
            "identity_continuity_pct": round(
                100 * (identity_opportunities - identity_switches)
                / max(identity_opportunities, 1), 3,
            ),
            "continuity_opportunities": identity_opportunities,
            "id_switches": identity_switches,
            "assigned_detections": identity_total,
        },
        "ball_proxy": {
            "label": "event-derived proxy holdout; not continuous ball ground truth",
            "held_out_event_anchors": ball_anchors,
            "proxy_anchor_mae_yd": (
                round(ball_weighted_error / ball_anchors, 4) if ball_anchors else None
            ),
        },
        "runtime": {
            "frames": runtime_frames,
            "seconds": round(runtime_seconds, 3),
            "state_updates_per_second": round(
                runtime_frames / max(runtime_seconds, 1e-9), 2
            ),
        },
        "training_seed": ck.get("training", {}).get("seed"),
    }
    summary = {
        "checkpoint": str(checkpoint), "partition": partition,
        "reports": reports, "aggregate": aggregate,
    }
    ck.setdefault("evaluation", {})[partition] = aggregate
    torch.save(ck, checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{ck.get('model_version', checkpoint.stem)}_{partition}_metrics.json"
    target.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    train_parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--windows-per-epoch", type=int, default=160)
    train_parser.add_argument("--device", default=M3Profile.device)
    train_parser.add_argument("--seed", type=int, default=0)
    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("checkpoint", type=Path)
    eval_parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    eval_parser.add_argument("--partition", choices=("val", "test"), default="test")
    eval_parser.add_argument("--device", default="cpu")
    eval_parser.add_argument("--max-seconds-per-half", type=float)
    gate_parser = sub.add_parser("gate")
    gate_parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args(argv)

    if args.command == "validate":
        report = validate_release(args.root)
        DEFAULT_OUTPUT.mkdir(parents=True, exist_ok=True)
        target = DEFAULT_OUTPUT / "data_validation.json"
        target.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"valid": report["valid"], "report": str(target), "split": report["split"]}, indent=2))
    elif args.command == "train":
        print(json.dumps(train(args.root, args.checkpoint, epochs=args.epochs,
                               windows_per_epoch=args.windows_per_epoch,
                               device=args.device, seed=args.seed), indent=2))
    elif args.command == "evaluate":
        result = evaluate(args.checkpoint, args.root, device=args.device,
                          partition=args.partition,
                          max_seconds_per_half=args.max_seconds_per_half)
        print(json.dumps({"reports": len(result["reports"]), "partition": args.partition}, indent=2))
    else:
        reports = [json.loads(path.read_text())["aggregate"] for path in args.reports]
        print(json.dumps(release_gate(reports), indent=2))


if __name__ == "__main__":
    main()
