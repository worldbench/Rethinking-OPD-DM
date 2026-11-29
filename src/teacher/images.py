"""Image decoding and native edit-condition batch construction."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Any

from src.teacher.edit_conditioning import EditConditionBatch, ResizeMetadata

I2I_MODEL_ALIGNMENT = 16


@dataclass(frozen=True)
class I2IGenerationGeometry:
    """Original and model-facing geometry for one I2I inference request.

    Native VAE/patch packing needs dimensions aligned to 16 pixels.  Aligned
    inputs pass through unchanged.  For an unusual non-aligned input, the
    source is padded only on the bottom/right for the model call and the
    decoded result is cropped back to the exact source dimensions.
    """

    original_size: tuple[int, int]  # PIL order: (width, height)
    model_size: tuple[int, int]  # PIL order: (width, height)

    @property
    def original_height_width(self) -> tuple[int, int]:
        return self.original_size[1], self.original_size[0]

    @property
    def model_height_width(self) -> tuple[int, int]:
        return self.model_size[1], self.model_size[0]

    @property
    def crop_box(self) -> tuple[int, int, int, int]:
        return (0, 0, self.original_size[0], self.original_size[1])


def decode_release_image(value: Any):
    from PIL import Image, ImageOps

    if all(hasattr(value, field) for field in ("tar_path", "offset", "size")):
        with open(value.tar_path, "rb") as handle:
            handle.seek(int(value.offset))
            payload = handle.read(int(value.size))
        with Image.open(io.BytesIO(payload)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    if isinstance(value, (str, bytes)):
        with Image.open(value) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    if not isinstance(value, dict) or not value.get("bytes"):
        raise ValueError("Release image must contain embedded bytes")
    with Image.open(io.BytesIO(value["bytes"])) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def fit_square(image, resolution: int):
    from PIL import Image, ImageOps

    return ImageOps.fit(image, (resolution, resolution), method=Image.Resampling.LANCZOS)


def i2i_generation_geometry(row: dict[str, Any], *, alignment: int = I2I_MODEL_ALIGNMENT):
    """Return exact I2I output geometry derived from the source image.

    ``TeacherConfig.inference_resolution`` remains the fallback for T2I and
    MI2I.  It must never override the source dimensions of an I2I request.
    """

    if str(row.get("input_mode", "")).lower() != "i2i":
        return None
    rl_resolution = row.get("_e5_rl_square_resolution")
    if rl_resolution is not None:
        if type(rl_resolution) is not int or rl_resolution != 512:
            raise ValueError("E5 I2I reward RL requires the frozen 512px square resolution")
        return None
    if alignment <= 0:
        raise ValueError("I2I model alignment must be positive")
    source_value = row.get("source_image")
    if source_value is None:
        raise ValueError("I2I generation requires source_image")
    width, height = decode_release_image(source_value).size
    if width <= 0 or height <= 0:
        raise ValueError(f"I2I source image has invalid size: {(width, height)}")
    model_size = (
        math.ceil(width / alignment) * alignment,
        math.ceil(height / alignment) * alignment,
    )
    return I2IGenerationGeometry((width, height), model_size)


def _pad_image_to_size(image, size: tuple[int, int]):
    from PIL import Image

    width, height = size
    if image.width > width or image.height > height:
        raise ValueError(f"I2I source image {image.size} exceeds model size {size}")
    if image.size == size:
        return image
    canvas = Image.new("RGB", size, "black")
    canvas.paste(image, (0, 0))
    return canvas


def resize_reference(image, *, area_budget: int, resolution: int, multiple: int = 16):
    """Resize one reference without cropping while respecting an aligned area budget."""
    from PIL import Image

    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid reference size: {image.size}")
    scale = min(
        math.sqrt(area_budget / float(width * height)),
        resolution / float(width),
        resolution / float(height),
    )
    resized_width = max(multiple, int(width * scale) // multiple * multiple)
    resized_height = max(multiple, int(height * scale) // multiple * multiple)
    while resized_width * resized_height > area_budget:
        if resized_width >= resized_height and resized_width > multiple:
            resized_width -= multiple
        elif resized_height > multiple:
            resized_height -= multiple
        else:
            raise ValueError("Reference pixel budget is too small for the alignment multiple")
    return image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)


def make_reference_montage(values: list[Any], resolution: int, max_references: int):
    """Historical plumbing helper; formal teacher configs never call this function."""
    from PIL import Image

    if len(values) < 2:
        raise ValueError("MI2I conditioning requires at least two references")
    selected = values[:max_references]
    columns = math.ceil(math.sqrt(len(selected)))
    rows = math.ceil(len(selected) / columns)
    cell_w = resolution // columns
    cell_h = resolution // rows
    canvas = Image.new("RGB", (resolution, resolution), "white")
    for index, value in enumerate(selected):
        image = fit_square(decode_release_image(value), min(cell_w, cell_h))
        x = (index % columns) * cell_w + (cell_w - image.width) // 2
        y = (index // columns) * cell_h + (cell_h - image.height) // 2
        canvas.paste(image, (x, y))
    return canvas


def _to_tensor(image):
    import torch
    from torchvision.transforms.functional import pil_to_tensor

    return pil_to_tensor(image).to(torch.float32).div(127.5).sub(1.0).unsqueeze(0)


def prepare_sample(
    row: dict[str, Any],
    resolution: int | tuple[int, int],
    max_references: int,
    *,
    alignment: int = 16,
    allow_missing_target: bool = False,
) -> EditConditionBatch:
    """Build a target plus a variable-length list of independent clean conditions."""
    from PIL import Image

    # Runtime probe overrides remain possible, but formal recipes are locked to 512.
    if isinstance(resolution, int):
        target_width = target_height = resolution
    else:
        if len(resolution) != 2:
            raise ValueError("resolution must be an int or (height, width)")
        target_height, target_width = (int(resolution[0]), int(resolution[1]))
    minimum_dimension = 64 if isinstance(resolution, int) else alignment
    if target_height < minimum_dimension or target_width < minimum_dimension:
        raise ValueError(f"resolution dimensions must be >={minimum_dimension}")
    if target_height % alignment or target_width % alignment:
        raise ValueError("resolution dimensions must be aligned")
    target_value = row.get("target_image")
    if target_value is None:
        if not allow_missing_target:
            raise ValueError("Training samples require target_image")
        from PIL import Image

        target = Image.new("RGB", (target_width, target_height), "black")
    else:
        if isinstance(resolution, int):
            target = fit_square(decode_release_image(target_value), resolution)
        else:
            target = decode_release_image(target_value).resize(
                (target_width, target_height), Image.Resampling.LANCZOS
            )
    mode = str(row["input_mode"]).lower()
    prompt = str(row["prompt"])
    conditions = []
    roles: list[str] = []
    metadata: list[ResizeMetadata] = []

    if mode == "t2i":
        pass
    elif mode == "i2i":
        source = decode_release_image(row["source_image"])
        geometry = row.get("_i2i_geometry")
        if geometry is not None:
            condition = _pad_image_to_size(source, geometry.model_size)
        elif isinstance(resolution, int):
            condition = fit_square(source, resolution)
        else:
            condition = source.resize((target_width, target_height), Image.Resampling.LANCZOS)
        conditions.append(_to_tensor(condition))
        roles.append("source")
        metadata.append(
            ResizeMetadata(
                reference_index=0,
                original_size=source.size,
                resized_size=condition.size,
                role="source",
            )
        )
    elif mode == "mi2i":
        values = list(row.get("reference_images") or ())
        limit = min(max_references, 10)
        if len(values) < 2:
            raise ValueError(f"MI2I requires 2..{limit} references, got {len(values)}")
        values = values[:limit]
        raw_roles = list(row.get("reference_roles") or ())
        area_budget = resolution * resolution // len(values)
        for index, value in enumerate(values):
            image = decode_release_image(value)
            resized = resize_reference(
                image,
                area_budget=area_budget,
                resolution=resolution,
                multiple=alignment,
            )
            role = str(raw_roles[index]).strip() if index < len(raw_roles) else ""
            role = role or "reference"
            conditions.append(_to_tensor(resized))
            roles.append(role)
            metadata.append(
                ResizeMetadata(
                    reference_index=index,
                    original_size=image.size,
                    resized_size=resized.size,
                    role=role,
                )
            )
    else:
        raise ValueError(f"Unsupported input_mode: {mode}")

    role_prefix = " ".join(f"[REF_{index} role={role}]" for index, role in enumerate(roles))
    grounded_prompt = f"{role_prefix} {prompt}".strip()
    batch = EditConditionBatch(
        target_image=_to_tensor(target),
        condition_images=tuple(conditions),
        reference_roles=tuple(roles),
        instruction=prompt,
        prompt=grounded_prompt,
        resize_metadata=tuple(metadata),
    )
    batch.validate(
        max_references=max_references,
        condition_pixel_budget=target_height * target_width,
    )
    return batch


def prepare_generation_sample(
    row: dict[str, Any], resolution: int | tuple[int, int], max_references: int
) -> EditConditionBatch:
    """Prepare a judge-manifest row without requiring a ground-truth target."""
    normalized = dict(row)
    normalized["target_image"] = None
    geometry = i2i_generation_geometry(normalized)
    if geometry is not None:
        normalized["_i2i_geometry"] = geometry
        resolution = geometry.model_height_width
    return prepare_sample(
        normalized,
        resolution,
        max_references,
        allow_missing_target=True,
    )
