import torch
import torch.nn.functional as F
import comfy
from comfy_extras.sam3d_body.utils import inputs_from_sam3_track


def _fill_invalid(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """valid=False の要素を直前の valid 値で埋める(forward-fill)。
    先頭から valid=False が続く区間は、最初に現れる valid 値で埋める(backward-fill)。"""
    out = values.clone()
    valid_list = valid.tolist()

    last_valid_val = None
    for f in range(out.shape[0]):
        if valid_list[f]:
            last_valid_val = out[f].clone()
        elif last_valid_val is not None:
            out[f] = last_valid_val

    if not valid_list[0]:
        first_valid_val = None
        for f in range(out.shape[0]):
            if valid_list[f]:
                first_valid_val = values[f].clone()
                break
        if first_valid_val is not None:
            for f in range(out.shape[0]):
                if valid_list[f]:
                    break
                out[f] = first_valid_val

    return out

def _median_filter_1d(values: torch.Tensor, k: int) -> torch.Tensor:
    """外れ値除去用の軽いメディアンフィルタ。k は奇数。"""
    if k <= 1:
        return values
    pad = k // 2
    v = values.view(1, 1, -1)
    v = F.pad(v, (pad, pad), mode="replicate")
    windows = v.unfold(-1, k, 1)  # (1,1,B,k)
    med = windows.median(dim=-1).values
    return med.view(-1)

def _smooth_1d(values: torch.Tensor, window: int) -> torch.Tensor:
    """中心対称ガウシアン重み付き移動平均。window は奇数。端は replicate padding。"""
    if window <= 1:
        return values
    if window % 2 == 0:
        window += 1  # 奇数に強制(中心対称にするため)

    sigma = window / 6.0  # 窓の端が概ね3σになるよう設定
    half = window // 2
    idx = torch.arange(-half, half + 1, device=values.device, dtype=values.dtype)
    kernel = torch.exp(-0.5 * (idx / sigma) ** 2)
    kernel = kernel / kernel.sum()

    v = values.view(1, 1, -1)
    v = F.pad(v, (half, half), mode="replicate")
    out = F.conv1d(v, kernel.view(1, 1, -1))
    return out.view(-1)




class CRV_StaticTrackCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "track_data": ("SAM3_TRACK_DATA",),
            "person_index": ("INT", {"default": 0, "min": 0, "max": 63}),
            "crop_width": ("INT", {"default": 512, "min": 1, "max": 8192}),
            "crop_height": ("INT", {"default": 768, "min": 1, "max": 8192}),
            "x_smooth_window": ("INT", {"default": 15, "min": 1, "max": 301, "step": 2}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "execute"
    CATEGORY = "CRV"

    def execute(self, images, track_data, person_index, crop_width, crop_height, x_smooth_window=15):
        B, H, W, C = images.shape
        per_frame_bboxes, _ = inputs_from_sam3_track(track_data, B, H, W)

        empty = torch.empty(
            (0, crop_height, crop_width, C),
            dtype=images.dtype, device=images.device
        )
        if per_frame_bboxes is None:
            return (empty,)

        num_tracks = per_frame_bboxes[0].shape[0]
        outputs = []
        target_fill = 0.85
        src = images.permute(0, 3, 1, 2)
        
        if num_tracks <= person_index:
            return (empty,)

        for k in (person_index,):
            boxes = torch.stack([per_frame_bboxes[f][k] for f in range(B)])
            boxes = boxes.to(device=images.device, dtype=torch.float32)

            # boxes は xyxy 形式: [x1, y1, x2, y2]
            x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
            bw = (x2 - x1).clamp_min(1)
            bh = (y2 - y1).clamp_min(1)

            valid = (
                torch.isfinite(boxes).all(dim=1)
                & (bw > 1) & (bh > 1)
            )
            if not bool(valid.any()):
                outputs.append(empty.clone())
                continue

            median_w = torch.median(bw[valid])
            median_h = torch.median(bh[valid])
            scale = torch.minimum(
                torch.tensor(crop_width * target_fill, device=images.device) / median_w,
                torch.tensor(crop_height * target_fill, device=images.device) / median_h,
            )

            center_y = torch.median(y1[valid] + bh[valid] * 0.5)

            raw_center_x = x1 + bw * 0.5
            center_x = _fill_invalid(raw_center_x, valid)
            median_k = min(5, x_smooth_window if x_smooth_window % 2 == 1 else x_smooth_window - 1)
            center_x = _median_filter_1d(center_x, median_k)
            center_x = _smooth_1d(center_x, x_smooth_window)

            half_w = crop_width * 0.5 / scale
            half_h = crop_height * 0.5 / scale

            theta = torch.zeros(
                (B, 2, 3), device=images.device, dtype=images.dtype
            )
            theta[:, 0, 0] = 2.0 * half_w / W
            theta[:, 1, 1] = 2.0 * half_h / H
            theta[:, 0, 2] = 2.0 * center_x / W - 1.0
            theta[:, 1, 2] = 2.0 * center_y / H - 1.0

            grid = F.affine_grid(
                theta, (B, C, crop_height, crop_width), align_corners=False
            )
            cropped = F.grid_sample(
                src, grid, mode="bilinear",
                padding_mode="border", align_corners=False
            ).permute(0, 2, 3, 1)


        return (cropped,)


NECK_IDX = 69
RHIP_IDX, LHIP_IDX = 10, 9
RSHOULDER_IDX, LSHOULDER_IDX = 6, 5


class CRV_DynamicPoseCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "mhr_pose_data": ("MHR_POSE_DATA",),
            "person_index": ("INT", {"default": 0, "min": 0, "max": 63}),
            "crop_width": ("INT", {"default": 512, "min": 1, "max": 8192}),
            "crop_height": ("INT", {"default": 768, "min": 1, "max": 8192}),
            "x_smooth_window": ("INT", {"default": 15, "min": 1, "max": 301, "step": 2}),
            "y_smooth_window": ("INT", {"default": 15, "min": 1, "max": 301, "step": 2}),
            "scale_smooth_window": ("INT", {"default": 45, "min": 1, "max": 601, "step": 2}),
            "max_scale_step": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 1.0, "step": 0.005}),
            "target_fill": ("FLOAT", { "default": 1.0, "min": 0.1, "max": 2.0, "step": 0.05,}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "CRV"

    @staticmethod
    def _rate_limit(values: torch.Tensor, max_step: float) -> torch.Tensor:
        if max_step <= 0:
            return values
        out = values.clone()
        for f in range(1, out.shape[0]):
            delta = out[f] - out[f - 1]
            delta = torch.clamp(delta, -max_step, max_step)
            out[f] = out[f - 1] + delta
        return out

    @staticmethod
    def _extract_person_signal(frames, person_index, B):
        """各フレームから該当personの (骨盤2D中心, 深度tz, focal_length) を取り出す。
        サイズ指標は深度ベース(focal/tz)にし、関節の姿勢変化(キック等)の影響を受けないようにする。"""
        cx = torch.zeros(B)
        cy = torch.zeros(B)
        depth = torch.zeros(B)
        focal = torch.zeros(B)
        valid = torch.zeros(B, dtype=torch.bool)

        for f in range(B):
            persons = frames[f]
            if person_index >= len(persons):
                continue
            p = persons[person_index]
            kp2d = p.get("pred_keypoints_2d")
            cam_t = p.get("pred_cam_t")
            fl = p.get("focal_length")
            if kp2d is None or cam_t is None or fl is None:
                continue

            kp = torch.as_tensor(kp2d, dtype=torch.float32)
            if kp.shape[0] <= max(RHIP_IDX, LHIP_IDX):
                continue
            pelvis = 0.5 * (kp[RHIP_IDX] + kp[LHIP_IDX])

            t = torch.as_tensor(cam_t, dtype=torch.float32).reshape(-1)
            if t.numel() < 3:
                continue
            tz = t[-1]
            f_val = torch.as_tensor(fl, dtype=torch.float32).reshape(-1)[0]

            if not (torch.isfinite(pelvis).all() and torch.isfinite(tz)
                    and torch.isfinite(f_val) and tz > 1e-3):
                continue

            cx[f], cy[f] = pelvis[0], pelvis[1]
            depth[f], focal[f] = tz, f_val
            valid[f] = True

        return cx, cy, depth, focal, valid

    # ---------- メイン処理 ----------

    def execute(self, images, mhr_pose_data, person_index, crop_width, crop_height,
                x_smooth_window=15, y_smooth_window=15,
                scale_smooth_window=45, max_scale_step=0.02, target_fill=1.0):
        B, H, W, C = images.shape
        frames = mhr_pose_data["frames"]
        src = images.permute(0, 3, 1, 2)

        empty = torch.empty((0, crop_height, crop_width, C), dtype=images.dtype, device=images.device)
        if len(frames) != B:
            return (empty,)

        cx, cy, depth, focal, valid = self._extract_person_signal(frames, person_index, B)
        if not bool(valid.any()):
            return (empty,)

        cx = cx.to(images.device)
        cy = cy.to(images.device)
        depth = depth.to(images.device)
        focal = focal.to(images.device)
        valid = valid.to(images.device)

        # --- 中心座標: fill -> 外れ値除去(メディアン) -> 平滑化 ---
        cx = _fill_invalid(cx, valid)
        cy = _fill_invalid(cy, valid)
        mk_x = min(5, x_smooth_window if x_smooth_window % 2 else x_smooth_window - 1)
        mk_y = min(5, y_smooth_window if y_smooth_window % 2 else y_smooth_window - 1)
        cx = _median_filter_1d(cx, mk_x)
        cy = _median_filter_1d(cy, mk_y)
        cx = _smooth_1d(cx, x_smooth_window)
        cy = _smooth_1d(cy, y_smooth_window)

        # --- スケール: 深度ベース(focal/tz)。姿勢(関節角度)の影響を受けない ---
        depth = _fill_invalid(depth, valid)
        focal = _fill_invalid(focal, valid)
        mk_s = min(5, scale_smooth_window if scale_smooth_window % 2 else scale_smooth_window - 1)
        depth = _median_filter_1d(depth, mk_s)
        focal = _median_filter_1d(focal, mk_s)

        apparent_size = focal / depth.clamp_min(1e-3)

        ref_size = torch.median(apparent_size[valid]) if bool(valid.any()) else apparent_size.mean()
        ref_px = target_fill * min(crop_width, crop_height)
        base_scale = ref_px / ref_size.clamp_min(1e-6)

        raw_scale = base_scale * (ref_size / apparent_size.clamp_min(1e-6))
        log_scale = torch.log(raw_scale.clamp_min(1e-6))
        log_scale = _smooth_1d(log_scale, scale_smooth_window)
        log_scale = self._rate_limit(log_scale, max_scale_step)
        scale = torch.exp(log_scale)

        half_w = crop_width * 0.5 / scale
        half_h = crop_height * 0.5 / scale

        # --- クロップ窓が画像外に出すぎないようクランプ(過剰ズームアウト時のガード込み) ---
        safe_half_w = torch.minimum(half_w, torch.tensor(W * 0.5, device=images.device))
        safe_half_h = torch.minimum(half_h, torch.tensor(H * 0.5, device=images.device))
        cx = torch.clamp(cx, safe_half_w, W - safe_half_w)
        cy = torch.clamp(cy, safe_half_h, H - safe_half_h)

        theta = torch.zeros((B, 2, 3), device=images.device, dtype=images.dtype)
        theta[:, 0, 0] = 2.0 * half_w / W
        theta[:, 1, 1] = 2.0 * half_h / H
        theta[:, 0, 2] = 2.0 * cx / W - 1.0
        theta[:, 1, 2] = 2.0 * cy / H - 1.0

        grid = F.affine_grid(theta, (B, C, crop_height, crop_width), align_corners=False)
        cropped = F.grid_sample(
            src, grid, mode="bilinear", padding_mode="border", align_corners=False
        ).permute(0, 2, 3, 1)

        return (cropped,)


NODE_CLASS_MAPPINGS = {
    "CRV_StaticTrackCrop": CRV_StaticTrackCrop,
    "CRV_DynamicPoseCrop": CRV_DynamicPoseCrop,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "CRV_StaticTrackCrop": "CRV Static Track Crop",
    "CRV_DynamicPoseCrop": "CRV DynamicPose Crop",
}
