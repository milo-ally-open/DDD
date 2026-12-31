import time

import torch

from .progress import make_progress, training_postfix, update_postfix


def _move_targets(targets, device, non_blocking=False):
    moved = []
    for target in targets:
        moved.append({
            key: value.to(device, non_blocking=non_blocking)
            if key in {
                "boxes", "labels", "fi_values", "fi_valid", "landmark_valid",
                "landmarks", "landmark_point_valid",
            }
            else value
            for key, value in target.items()
        })
    return moved


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    strides,
    gradient_clip_norm=None,
    log_interval=1,
    progress_width=24,
    batch_callback=None,
    batch_callback_batches=0,
    epoch=1,
    total_epochs=1,
    amp_enabled=False,
    scaler=None,
    channels_last=False,
    amp_dtype=torch.bfloat16,
    loss_weights=None,
    frozen_modules=(),
    stage_name=None,
):
    model.train()
    for module_name in frozen_modules:
        module = getattr(model, module_name, None)
        if module is not None:
            module.eval()
    sums = None
    positive_sum = None
    batch_count = 0
    image_count = 0
    positive_count = 0
    optimizer_steps = 0
    skipped_updates = 0
    started = time.time()
    epoch_batches = len(loader)
    progress = make_progress(
        loader,
        total=epoch_batches,
        desc=f"{epoch}/{total_epochs}",
        progress_width=progress_width,
    )
    for batch_index, (images, targets) in enumerate(progress, start=1):
        memory_format = torch.channels_last if channels_last else torch.contiguous_format
        images = images.to(device, non_blocking=device.type == "cuda", memory_format=memory_format)
        targets = _move_targets(targets, device, non_blocking=device.type == "cuda")
        face_boxes = (
            [target["boxes"] for target in targets]
            if getattr(criterion, "requires_fi", True)
            and (
                loss_weights is None
                or float(loss_weights.get("fatigue_index", 0.0)) > 0
                or float(loss_weights.get("eye_mouth", 0.0)) > 0
            )
            else None
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            outputs = model(images, face_boxes=face_boxes)
            if getattr(criterion, "requires_fi", False):
                losses = criterion(outputs, targets, strides, loss_weights=loss_weights)
            else:
                losses = criterion(outputs, targets, strides)
        if not losses["total"].requires_grad:
            # Skip backward/step when frozen modules and empty targets leave no differentiable loss.
            skipped_updates += 1
        elif scaler is not None and scaler.is_enabled():
            previous_scale = scaler.get_scale()
            scaler.scale(losses["total"]).backward()
            if gradient_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < previous_scale:
                skipped_updates += 1
            else:
                optimizer_steps += 1
        else:
            losses["total"].backward()
            if gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()
            optimizer_steps += 1

        log_names = (
            "total", "detection", "classification", "box_regression", "fatigue_index",
            "eye_region", "mouth_region", "region_attention",
        )
        detached_losses = {
            name: losses.get(name, losses["total"] * 0.0).detach().float()
            for name in log_names
        }
        detached_positive = losses.get("positive_count", images.new_zeros(())).detach().float()
        if sums is None:
            sums = detached_losses
            positive_sum = detached_positive
        else:
            for name in log_names:
                sums[name] = sums[name] + detached_losses[name]
            positive_sum = positive_sum + detached_positive
        running_losses = [sums[name] / (batch_count + 1) for name in log_names]
        detached = torch.stack(running_losses + [positive_sum])
        values = detached.cpu().tolist() if batch_index % max(log_interval, 1) == 0 or batch_index == epoch_batches else None
        if values is not None:
            positive_count = int(values[-1])
        batch_count += 1
        image_count += images.shape[0]

        if batch_callback is not None and batch_index <= batch_callback_batches:
            batch_callback(batch_index, images, targets)

        if values is not None:
            memory = (
                f"gpu_mem={torch.cuda.max_memory_allocated(device) / 1024**3:.2f}G"
                if device.type == "cuda"
                else "gpu_mem=--"
            )
            postfix = training_postfix(
                desc=f"{epoch}/{total_epochs}",
                total=epoch_batches,
                running_total=values[0],
                box=values[3],
                classification=values[2],
                fatigue_index=values[4],
                eye=values[5],
                mouth=values[6],
                learning_rate=optimizer.param_groups[0]["lr"],
                memory=memory.removeprefix("gpu_mem="),
                positives=int(values[-1]),
                progress_width=progress_width,
                compact=getattr(progress, "_hifunet_compact", False),
            )
            update_postfix(progress, postfix)
    progress.close()
    averaged = torch.stack([value / max(batch_count, 1) for value in sums.values()]).cpu().tolist()
    result = dict(zip(sums, averaged))
    result["positive_count"] = positive_count
    result["images"] = image_count
    result["optimizer_steps"] = optimizer_steps
    result["skipped_updates"] = skipped_updates
    result["seconds"] = time.time() - started
    result["images_per_second"] = image_count / max(result["seconds"], 1e-9)
    return result
