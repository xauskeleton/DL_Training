import math
import sys
from typing import Dict

import torch
import torch.nn as nn
from tqdm.auto import tqdm


def check_prompt_and_label_masking(
    dataset,
    tokenizer,
    num_samples: int = 2,
) -> None:
    """
    Sanity Check 0 (Karpathy Recipe cho Causal LM Summarization):
    - Kiểm tra phần prompt/bài báo đã bị mask `labels == -100`.
    - Kiểm tra phần tóm tắt + EOS không bị mask và khớp đúng `input_ids`.
    - In mẫu prompt và target giải mã trực tiếp sau Dataset để kiểm tra bằng mắt.
    """
    n_check = min(num_samples, len(dataset))
    assert n_check > 0, "Dataset rỗng!"

    for idx in range(n_check):
        sample = dataset[idx]
        input_ids = sample["input_ids"]
        labels = sample["labels"]
        assert len(input_ids) == len(labels), "Độ dài input_ids và labels không khớp!"

        masked_cnt = sum(1 for v in labels if v == -100)
        unmasked_pairs = [(i_id, l_id) for i_id, l_id in zip(input_ids, labels) if l_id != -100]
        assert masked_cnt > 0, f"Mẫu {idx} không có phần prompt bị mask (-100)!"
        assert len(unmasked_pairs) > 0, f"Mẫu {idx} bị mask toàn bộ, không còn token tóm tắt để học!"
        assert all(i_id == l_id for i_id, l_id in unmasked_pairs), (
            f"Mẫu {idx} có token nhãn khác input_ids!"
        )

        if idx == 0:
            prompt_only_ids = [i_id for i_id, l_id in zip(input_ids, labels) if l_id == -100]
            target_only_ids = [l_id for l_id in labels if l_id != -100]
            prompt_preview = tokenizer.decode(prompt_only_ids, skip_special_tokens=False)
            target_preview = tokenizer.decode(target_only_ids, skip_special_tokens=False)
            print(
                f"[Sanity Check 0] Mẫu 0 | total_tokens={len(input_ids)} | "
                f"masked_prompt={masked_cnt} | unmasked_summary={len(unmasked_pairs)}"
            )
            print(f"  Prompt preview (cuối): ...{prompt_preview[-220:]!r}")
            print(f"  Target preview       : {target_preview[:200]!r}")


@torch.no_grad()
def check_initial_causal_lm_loss(
    model: nn.Module,
    dataset,
    collator,
    device: torch.device,
    batch_size: int = 2,
) -> float:
    """
    Sanity Check 1 (Karpathy Recipe):
    Chạy 1 forward pass không tính gradient trên batch nhỏ để xác nhận loss ban đầu hữu hạn > 0.
    """
    was_training = model.training
    model.eval()
    n = min(batch_size, len(dataset))
    batch = collator([dataset[i] for i in range(n)])
    batch = {k: v.to(device) for k, v in batch.items()}

    out = model(**batch)
    init_loss = float(out.loss.item())
    model.train(was_training)

    print(f"[Sanity Check 1] Initial Causal LM Loss (trên phần tóm tắt) = {init_loss:.4f}")
    assert math.isfinite(init_loss) and init_loss > 0.0, f"Initial loss bất thường: {init_loss}"
    return init_loss


def check_overfit_tiny_batch(
    model: nn.Module,
    dataset,
    collator,
    device: torch.device,
    mode: str = "lora",
    steps: int = 12,
    lr: float = 5e-4,
) -> float:
    """
    Sanity Check 2 (Karpathy Recipe):
    Kiểm tra dòng chảy gradient (`backward()`, `zero_grad()`, `step()`) và khả năng giảm loss
    trên 1 batch nhỏ (2 mẫu), sau đó khôi phục nguyên trạng trọng số ban đầu trước khi train thật.
    """
    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert trainable_named, "Không có tham số nào requires_grad=True!"

    # Lưu bản sao các tham số trainable lên CPU để khôi phục sạch sau sanity check
    saved_trainable: Dict[str, torch.Tensor] = {
        n: p.detach().cpu().clone() for n, p in trainable_named
    }

    model.train()
    batch = collator([dataset[i] for i in range(min(2, len(dataset)))])
    batch = {k: v.to(device) for k, v in batch.items()}

    params = [p for _, p in trainable_named]
    if str(mode).lower() == "full_ft":
        # Dùng SGD không momentum để không tốn thêm VRAM cho optimizer states trên 0.5B FP32
        optimizer = torch.optim.SGD(params, lr=1e-4)
        n_steps = 3
    else:
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        n_steps = steps

    first_loss = 0.0
    last_loss = 0.0
    grad_verified = False

    for step_idx in tqdm(
        range(1, n_steps + 1),
        desc="[Sanity Check 2] Overfit",
        leave=False,
        dynamic_ncols=True,
        mininterval=1.0 if sys.stderr.isatty() else 5.0,
    ):
        optimizer.zero_grad(set_to_none=True)
        out = model(**batch)
        loss = out.loss
        loss.backward()

        if not grad_verified:
            grad_norm = sum(
                float(p.grad.detach().abs().sum().item())
                for p in params
                if p.grad is not None
            )
            assert grad_norm > 0.0, "Không có gradient truyền ngược qua tham số được học!"
            grad_verified = True
            first_loss = float(loss.item())

        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()
        last_loss = float(loss.item())

    # Khôi phục chính xác trọng số ban đầu
    with torch.no_grad():
        for n, p in trainable_named:
            p.copy_(saved_trainable[n].to(p.device, dtype=p.dtype))

    del saved_trainable, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[Sanity Check 2] Tiny-batch check ({mode}, {n_steps} bước): "
        f"loss {first_loss:.4f} -> {last_loss:.4f} | Grad flow & restore: OK"
    )
    assert last_loss < first_loss, f"Loss không giảm khi overfit batch nhỏ ({first_loss:.4f} -> {last_loss:.4f})"
    return last_loss
