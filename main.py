import argparse
import copy
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
import torch

from src.dataset import (
    CLASS_NAMES,
    NUM_CLASSES,
    analyze_dataset_eda,
    download_african_wildlife,
    get_detection_dataloaders,
)
from src.engine import (
    evaluate_faster_rcnn,
    evaluate_yolov1,
    fit_detection,
    measure_fps,
)
from src.metrics import compute_iou_matrix, verify_metrics_against_libraries
from src.models import YOLOv1Loss, build_model
from src.sanity_check import (
    check_dataloader_and_draw_samples,
    check_initial_loss_detection,
    check_overfit_single_batch_detection,
)
from src.utils import (
    build_optimizer,
    build_scheduler,
    count_parameters,
    count_total_parameters,
    get_device,
    load_checkpoint,
    load_config,
    save_json,
    set_seed,
)
from src.visualize import (
    plot_dataset_eda,
    plot_error_analysis_grid,
    plot_per_class_ap,
    plot_training_curves,
)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _default_config() -> Dict[str, Any]:
    return {
        "project_name": "p3_frcnn_mobilenetv3_baseline",
        "description": "",
        "data": {
            "data_dir": "./data/african-wildlife",
            "batch_size": 4,
            "num_workers": 2,
            "num_classes": 4,
            "img_size": 448,
        },
        "model": {
            "name": "faster_rcnn_mobilenet_v3",
            "pretrained": True,
            "trainable_backbone_layers": 6,
            "min_size": 512,
            "max_size": 800,
            "rpn_post_nms_top_n_train": 1000,
            "rpn_post_nms_top_n_test": 1000,
            "anchor_mode": "default",
            "box_nms_thresh": 0.5,
            "box_score_thresh": 0.05,
            "grid_size": 7,
            "num_boxes": 2,
            "dropout": 0.2,
            "decode_conf_thresh": 0.05,
        },
        "loss": {
            "lambda_coord": 5.0,
            "lambda_obj": 1.0,
            "lambda_noobj": 0.5,
            "lambda_class": 1.0,
        },
        "train": {
            "seeds": [42],
            "epochs": 15,
            "patience": 3,
            "grad_clip": 10.0,
            "optimizer": {
                "name": "sgd",
                "lr": 0.005,
                "momentum": 0.9,
                "weight_decay": 0.0005,
            },
            "scheduler": {
                "name": "multistep",
                "milestones": [10],
                "gamma": 0.1,
            },
        },
        "output": {
            "checkpoint_dir": "./outputs/checkpoints",
            "log_dir": "./outputs/logs",
            "figure_dir": "./outputs/figures",
            "result_dir": "./outputs/results",
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Huấn luyện và đánh giá Faster R-CNN (P3) & Mini YOLOv1 (P4A) trên African Wildlife"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Đường dẫn file YAML cấu hình thí nghiệm",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Ghi đè danh sách seed")
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch tối đa")
    parser.add_argument("--batch_size", type=int, default=None, help="Ghi đè batch size")
    parser.add_argument("--num_workers", type=int, default=None, help="Ghi đè num_workers")
    parser.add_argument("--data_dir", type=str, default=None, help="Ghi đè thư mục dữ liệu")
    parser.add_argument("--skip_sanity_check", action="store_true", help="Bỏ qua Karpathy sanity check")
    parser.add_argument("--eda_only", action="store_true", help="Chỉ chạy EDA bộ dữ liệu rồi thoát")
    parser.add_argument(
        "--verify_metrics",
        action="store_true",
        help="Chỉ đối chiếu IoU / NMS / AP tự viết với torchvision & torchmetrics rồi thoát",
    )
    parser.add_argument(
        "--nms_sweep",
        type=float,
        nargs="+",
        default=None,
        help="Quét ngưỡng NMS trên checkpoint tốt nhất của Faster R-CNN (ví dụ: 0.3 0.5 0.7)",
    )
    return parser.parse_args()


def _select_error_analysis_samples(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    max_samples: int = 6,
    conf_thresh: float = 0.25,
) -> List[Dict[str, Any]]:
    """
    Chọn các ảnh có nhiều lỗi nhất (bỏ sót GT hoặc false positive cao)
    để trực quan hóa phân tích lỗi trong báo cáo.
    """
    scored: List[tuple] = []
    for pred, gt in zip(predictions, ground_truths):
        img_path = gt.get("image_path")
        if not img_path or not os.path.exists(img_path):
            continue
        gt_boxes = gt["boxes"]
        gt_labels = gt["labels"]
        keep_mask = pred["scores"] >= conf_thresh
        p_boxes = pred["boxes"][keep_mask]
        p_scores = pred["scores"][keep_mask]
        p_labels = pred["labels"][keep_mask]

        n_gt = len(gt_boxes)
        n_pred = len(p_boxes)
        matched = 0
        if n_gt > 0 and n_pred > 0:
            ious = compute_iou_matrix(gt_boxes, p_boxes)
            for gi in range(n_gt):
                same_cls = p_labels == gt_labels[gi]
                if torch.any(same_cls) and float(ious[gi, same_cls].max().item()) >= 0.5:
                    matched += 1
        fn_cnt = max(0, n_gt - matched)
        fp_cnt = max(0, n_pred - matched)
        err_score = fn_cnt * 2 + fp_cnt
        scored.append(
            (
                err_score,
                fn_cnt,
                fp_cnt,
                {
                    "image_path": img_path,
                    "gt_boxes": gt_boxes,
                    "gt_labels": gt_labels,
                    "pred_boxes": p_boxes,
                    "pred_scores": p_scores,
                    "pred_labels": p_labels,
                    "subtitle": f"GT={n_gt}",
                    "error_note": f"Pred={n_pred}, FN={fn_cnt}, FP={fp_cnt}",
                },
            )
        )

    scored.sort(key=lambda x: x[0], reverse=True)
    out: List[Dict[str, Any]] = []
    for _, _, _, item in scored[:max_samples]:
        with Image.open(item["image_path"]) as im:
            item["image"] = im.convert("RGB")
        out.append(item)
    return out


def run_experiment(
    cfg: Dict[str, Any],
    skip_sanity_check: bool = False,
    nms_sweep: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Chạy đầy đủ 1 cấu hình thí nghiệm (Faster R-CNN hoặc Mini YOLOv1) trên FP32."""
    device = get_device()
    project_name = str(cfg.get("project_name", "detection_exp"))
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    out_cfg = cfg["output"]

    data_dir = str(data_cfg.get("data_dir", "./data/african-wildlife"))
    batch_size = int(data_cfg.get("batch_size", 4))
    num_workers = int(data_cfg.get("num_workers", 2))
    img_size = int(data_cfg.get("img_size", 448))
    model_name = str(model_cfg.get("name", "faster_rcnn_mobilenet_v3")).lower()
    is_frcnn = "faster" in model_name or "frcnn" in model_name
    grid_size = int(model_cfg.get("grid_size", 7))
    num_boxes = int(model_cfg.get("num_boxes", 2))
    nms_thresh = float(model_cfg.get("box_nms_thresh", 0.5))

    seeds = [int(s) for s in train_cfg.get("seeds", [42])]
    epochs = int(train_cfg.get("epochs", 15))
    patience = int(train_cfg.get("patience", 3))

    ckpt_dir = Path(out_cfg.get("checkpoint_dir", "./outputs/checkpoints")) / project_name
    log_root = Path(out_cfg.get("log_dir", "./outputs/logs")) / project_name
    fig_dir = Path(out_cfg.get("figure_dir", "./outputs/figures"))
    res_dir = Path(out_cfg.get("result_dir", "./outputs/results"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"THÍ NGHIỆM: {project_name} | Model: {model_name} | Device: {device} | FP32")
    print("=" * 72)

    train_loader, val_loader, test_loader, _ = get_detection_dataloaders(
        model_family=model_name,
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        img_size=img_size,
        grid_size=grid_size,
    )

    criterion: Optional[YOLOv1Loss] = None
    if not is_frcnn:
        loss_cfg = cfg.get("loss", {})
        criterion = YOLOv1Loss(
            grid_size=grid_size,
            num_boxes=num_boxes,
            num_classes=int(data_cfg.get("num_classes", NUM_CLASSES)),
            lambda_coord=float(loss_cfg.get("lambda_coord", 5.0)),
            lambda_obj=float(loss_cfg.get("lambda_obj", 1.0)),
            lambda_noobj=float(loss_cfg.get("lambda_noobj", 0.5)),
            lambda_class=float(loss_cfg.get("lambda_class", 1.0)),
        )

    per_seed_results: List[Dict[str, Any]] = []
    last_ckpt_path = ""
    total_params = 0
    trainable_params = 0

    for idx, seed in enumerate(seeds):
        set_seed(seed)
        model = build_model(cfg).to(device)
        total_params = count_total_parameters(model)
        trainable_params = count_parameters(model)
        print(
            f"[Seed {seed}] Total params: {total_params:,} | Trainable params: {trainable_params:,}"
        )

        if idx == 0 and not skip_sanity_check:
            check_dataloader_and_draw_samples(
                loader=train_loader,
                model_family=model_name,
                save_path=str(fig_dir / f"{project_name}_dataloader_samples.png"),
            )
            check_initial_loss_detection(
                model=model,
                loader=train_loader,
                model_family=model_name,
                device=device,
                criterion=criterion,
            )
            check_overfit_single_batch_detection(
                model=model,
                loader=train_loader,
                model_family=model_name,
                device=device,
                criterion=criterion,
            )

        optimizer = build_optimizer(model, cfg)
        scheduler = build_scheduler(optimizer, cfg, epochs=epochs)

        ckpt_path = str(ckpt_dir / f"best_seed{seed}.pt" if len(seeds) > 1 else ckpt_dir / "best_model.pt")
        last_ckpt_path = ckpt_path

        train_out = fit_detection(
            model=model,
            model_family=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            epochs=epochs,
            patience=patience,
            checkpoint_path=ckpt_path,
            log_dir=str(log_root / f"seed_{seed}"),
            config=cfg,
            criterion=criterion,
        )

        # Nạp checkpoint tốt nhất để đánh giá đúng 1 lần trên tập Test
        load_checkpoint(model, ckpt_path, device)
        model.eval()

        if is_frcnn:
            test_metrics, test_preds, test_gts = evaluate_faster_rcnn(
                model=model,
                loader=test_loader,
                device=device,
                collect_samples=True,
            )
            sample_inputs = [
                test_loader.dataset[i][0].to(device)
                for i in range(min(20, len(test_loader.dataset)))
            ]
            fps_info = measure_fps(
                predict_one_fn=lambda x: model([x]),
                sample_inputs=sample_inputs,
                device=device,
            )
        else:
            decode_conf = float(model_cfg.get("decode_conf_thresh", 0.05))
            test_metrics, test_preds, test_gts = evaluate_yolov1(
                model=model,
                loader=test_loader,
                device=device,
                grid_size=grid_size,
                num_boxes=num_boxes,
                decode_conf_thresh=decode_conf,
                nms_thresh=nms_thresh,
                collect_samples=True,
            )
            sample_inputs = [
                test_loader.dataset[i][0].unsqueeze(0).to(device)
                for i in range(min(20, len(test_loader.dataset)))
            ]
            fps_info = measure_fps(
                predict_one_fn=lambda x: model(x),
                sample_inputs=sample_inputs,
                device=device,
            )

        print(
            f"\n[TEST RESULT - {project_name} | seed={seed}] "
            f"mAP@0.5={test_metrics['mAP_50']*100:.2f}% | "
            f"mAP@[0.5:0.95]={test_metrics['mAP_50_95']*100:.2f}% | "
            f"Small-Obj AP@0.5={test_metrics['small_obj_mAP_50']*100:.2f}% | "
            f"FPS={fps_info['fps']:.1f} ({fps_info['latency_ms']:.1f} ms/img)"
        )
        print(f"  Per-class AP@0.5: {test_metrics['ap50_per_class']}")

        if idx == 0:
            plot_training_curves(
                train_out["history"],
                exp_name=project_name,
                save_path=str(fig_dir / f"{project_name}_curves.png"),
            )
            plot_per_class_ap(
                test_metrics["ap50_per_class"],
                title=f"{project_name} — Per-Class AP@0.5 (Test)",
                save_path=str(fig_dir / f"{project_name}_per_class_ap.png"),
            )
            err_samples = _select_error_analysis_samples(test_preds, test_gts, max_samples=6)
            if err_samples:
                plot_error_analysis_grid(
                    err_samples,
                    save_path=str(fig_dir / f"{project_name}_error_analysis.png"),
                    title=f"{project_name} — Test Error Analysis (GT vs Pred)",
                )

        # Quét ngưỡng NMS cho Faster R-CNN nếu được yêu cầu (P3 Ablation 4)
        if is_frcnn and nms_sweep and idx == 0:
            nms_rows: List[Dict[str, Any]] = []
            orig_nms = model.roi_heads.nms_thresh
            for nms_val in nms_sweep:
                model.roi_heads.nms_thresh = float(nms_val)
                sw_metrics, _, _ = evaluate_faster_rcnn(
                    model=model, loader=test_loader, device=device
                )
                nms_rows.append(
                    {
                        "label": f"NMS={nms_val:.1f}",
                        "nms_thresh": float(nms_val),
                        "mAP_50": sw_metrics["mAP_50"],
                        "mAP_50_95": sw_metrics["mAP_50_95"],
                        "precision": sw_metrics["precision"],
                        "recall": sw_metrics["recall"],
                        "small_obj_mAP_50": sw_metrics["small_obj_mAP_50"],
                    }
                )
                print(
                    f"  [NMS Sweep={nms_val:.1f}] mAP@0.5={sw_metrics['mAP_50']*100:.2f}% | "
                    f"mAP@[0.5:0.95]={sw_metrics['mAP_50_95']*100:.2f}% | Recall={sw_metrics['recall']*100:.2f}%"
                )
            model.roi_heads.nms_thresh = orig_nms
            save_json(nms_rows, str(res_dir / f"{project_name}_nms_ablation.json"))

        per_seed_results.append(
            {
                "seed": seed,
                "best_epoch": train_out["best_epoch"],
                "stopped_epoch": train_out["stopped_epoch"],
                "best_val_map50": train_out["best_val_map50"],
                "avg_epoch_time_sec": train_out["avg_epoch_time_sec"],
                "total_train_time_sec": train_out["total_train_time_sec"],
                "test_metrics": test_metrics,
                "fps": fps_info["fps"],
                "latency_ms": fps_info["latency_ms"],
                "checkpoint_path": ckpt_path,
            }
        )

    first = per_seed_results[0]
    summary = {
        "project_name": project_name,
        "description": cfg.get("description", ""),
        "model_name": model_name,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "best_epoch": first["best_epoch"],
        "stopped_epoch": first["stopped_epoch"],
        "best_val_map50": first["best_val_map50"],
        "avg_epoch_time_sec": first["avg_epoch_time_sec"],
        "total_train_time_sec": first["total_train_time_sec"],
        "test_metrics": first["test_metrics"],
        "fps": first["fps"],
        "latency_ms": first["latency_ms"],
        "checkpoint_path": last_ckpt_path,
        "per_seed": per_seed_results,
    }
    save_json(summary, str(res_dir / f"{project_name}_summary.json"))
    return summary


def main() -> None:
    args = parse_args()
    cfg = _deep_merge(_default_config(), load_config(args.config))

    if args.seeds is not None:
        cfg["train"]["seeds"] = args.seeds
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.data_dir is not None:
        cfg["data"]["data_dir"] = args.data_dir

    data_dir = str(cfg["data"]["data_dir"])
    res_dir = Path(cfg["output"].get("result_dir", "./outputs/results"))
    fig_dir = Path(cfg["output"].get("figure_dir", "./outputs/figures"))

    if args.verify_metrics:
        report = verify_metrics_against_libraries(seed=42)
        save_json(report, str(res_dir / "metrics_verification.json"))
        return

    if args.eda_only:
        download_african_wildlife(data_dir)
        eda = analyze_dataset_eda(
            data_dir=data_dir,
            output_json_path=str(res_dir / "african_wildlife_eda.json"),
        )
        plot_dataset_eda(eda, save_path=str(fig_dir / "african_wildlife_eda.png"))
        print(
            f"[EDA] Tổng ảnh: {eda['total_images']} | Tổng objects: {eda['total_objects']} | "
            f"Theo lớp: {eda['total_class_counts']}"
        )
        return

    run_experiment(
        cfg=cfg,
        skip_sanity_check=args.skip_sanity_check,
        nms_sweep=args.nms_sweep,
    )


if __name__ == "__main__":
    main()
