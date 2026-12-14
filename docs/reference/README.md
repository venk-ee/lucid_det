# API Reference

Package-by-package map of the main `lucid_det` packages and public symbols.

| Package | Key Symbols | Entry File |
| :--- | :--- | :--- |
| `models` | `RTMDet`, `YOLOX`, `NanoDetPlus`, `YOLOv1`, `SingleStageDetector`, `MODEL_MAP`, `build_detector`, `build_rtmdet`, `build_yolox`, `build_nanodet_plus`, `build_yolov1` | [`models/__init__.py`](../../models/__init__.py) |
| `backbones` | `CSPNeXt`, `CSPDarknet`, `ShuffleNetV2`, `Darknet24`, `BACKBONE_MAP`, `build_backbone` | [`backbones/__init__.py`](../../backbones/__init__.py) |
| `necks` | `CSPNeXtPAFPN`, `YOLOXPAFPN`, `GhostPAN`, `IdentityNeck`, `NECK_MAP`, `build_neck` | [`necks/__init__.py`](../../necks/__init__.py) |
| `heads` | `SepBNHead`, `YOLOXHead`, `NanoDetPlusHead`, `NanoDetPlusOutput`, `YOLOv1Head`, `HEAD_MAP`, `build_head` | [`heads/__init__.py`](../../heads/__init__.py) |
| `assigners` | `DynamicSoftLabelAssigner`, `dynamic_soft_label_assign`, `ASSIGNER_MAP`, `build_assigner` | [`assigners/__init__.py`](../../assigners/__init__.py) |
| `losses` | `det_loss`, `QualityFocalLoss`, `DistributionFocalLoss`, `NanoDetPlusLoss`, `GIoULoss`, `CIoULoss`, `IoULoss`, `BCEWithLogitsLoss`, `YOLOv1Loss`, `encode_yolov1_targets`, `resolve_cls_loss`, `resolve_box_loss`, `resolve_assigner` | [`losses/__init__.py`](../../losses/__init__.py) |
| `core` | `DetectionOutput`, `box_iou`, `box_giou`, `box_ciou`, `box_area`, `batched_nms`, `multiclass_nms`, `multiclass_nms_batch`, `generate_points_priors`, `decode_ltrb_to_xyxy`, `encode_xyxy_to_ltrb`, `box_xywh_to_xyxy`, `box_xyxy_to_xywh` | [`core/__init__.py`](../../core/__init__.py) |
| `datasets` | `DetDataset`, `det_collate`, `scale_boxes`, `build_det_transform` | [`datasets/__init__.py`](../../datasets/__init__.py) |
| `transforms` | `DetectionTransform`, `build_det_transform`, `letterbox_image`, `letterbox_boxes_coco`, `unletterbox_boxes_xyxy`, `mosaic_augment`, `mixup_augment` | [`transforms/__init__.py`](../../transforms/__init__.py) |
| `engine` | `ModelEMA`, `COCOEvaluator`, `eval_bbox`, `get_eval_backend`, `load_coco`, `build_lr_scheduler`, `get_warmup_cosine_lambda` | [`engine/__init__.py`](../../engine/__init__.py) |
| `runners` | `generic_train`, `build_optimizer`, `set_seed`, `train_one_epoch`, `val_one_epoch`, `save_checkpoint`, `load_checkpoint` | [`runners/__init__.py`](../../runners/__init__.py) |
| `training_scripts` | `training_scripts.base_config`: `BaseTrainConfig`, `DataConfig`, `OptimConfig`, `EvalConfig`; `training_scripts.common`: `add_common_training_args`, `apply_common_training_args` | [`training_scripts/base_config.py`](../../training_scripts/base_config.py) |
| `weights` | `ModelWeightPreset`, `CheckpointEnvelope`, `ConversionReport`, `WEIGHT_CONVERTERS`, `WEIGHT_PRESETS`, `get_converter`, `get_preset`, `list_presets` | [`weights/__init__.py`](../../weights/__init__.py) |
| `tools` | `sanity.py`, `convert_weights.py`, `infer.py`, `convert_voc_to_coco.py`, `make_dummy_data.py` | [`tools/infer.py`](../../tools/infer.py) |
| `export_scripts` | `ExportResult`, `export_to_onnx`, `verify_onnx`, `run_family_export` | [`export_scripts/__init__.py`](../../export_scripts/__init__.py) |
