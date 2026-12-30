import os
import gc
import math

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T

from PIL import Image
from torchvision.transforms.functional import InterpolationMode

from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
)
from transformers.generation import GenerationMixin


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MODEL_CACHE = {}

# OOM helper

def is_oom_error(error):
    seen = set()

    while error is not None and id(error) not in seen:
        seen.add(id(error))

        if isinstance(
            error,
            (MemoryError, torch.cuda.OutOfMemoryError),
        ):
            return True

        message = str(error).lower()

        if any(text in message for text in (
            "out of memory",
            "cannot allocate memory",
            "can't allocate memory",
        )):
            return True

        error = error.__cause__ or error.__context__

    return False


# InternVL helpers

def _is_internvl_model(model_or_id):
    model_id = (
        model_or_id
        if isinstance(model_or_id, str)
        else getattr(model_or_id, "model_id", "")
    )
    return "internvl" in (model_id or "").lower()


def _get_module_device(module):
    try:
        return next(module.parameters()).device
    except Exception as error:
        if is_oom_error(error):
            raise
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )


def _get_module_dtype(module):
    try:
        return next(module.parameters()).dtype
    except Exception as error:
        if is_oom_error(error):
            raise
        return torch.float32


def _build_internvl_device_map(model_id):
    short_name = model_id.split("/")[-1]

    if torch.cuda.device_count() <= 1:
        return None

    num_layers_lookup = {
        "InternVL2-1B": 24,
        "InternVL2-2B": 24,
        "InternVL2-4B": 32,
        "InternVL2-8B": 32,
        "InternVL2-26B": 48,
        "InternVL2-40B": 60,
        "InternVL2-Llama3-76B": 80,
    }

    num_layers = num_layers_lookup.get(short_name)

    if num_layers is None:
        return None

    world_size = torch.cuda.device_count()
    device_map = {}

    layers_per_gpu = math.ceil(
        num_layers / (world_size - 0.5)
    )
    layers_per_gpu = [layers_per_gpu] * world_size
    layers_per_gpu[0] = math.ceil(
        layers_per_gpu[0] * 0.5
    )

    layer_count = 0

    for gpu_idx, count in enumerate(layers_per_gpu):
        for _ in range(count):
            if layer_count >= num_layers:
                break

            device_map[
                f"language_model.model.layers.{layer_count}"
            ] = gpu_idx

            layer_count += 1

    device_map["vision_model"] = 0
    device_map["mlp1"] = 0
    device_map["language_model.model.tok_embeddings"] = 0
    device_map["language_model.model.embed_tokens"] = 0
    device_map["language_model.output"] = 0
    device_map["language_model.model.norm"] = 0
    device_map["language_model.model.rotary_emb"] = 0
    device_map["language_model.lm_head"] = 0
    device_map[
        f"language_model.model.layers.{num_layers - 1}"
    ] = 0

    return device_map


def _internvl_build_transform(input_size=448):
    return T.Compose([
        T.Lambda(
            lambda image: (
                image.convert("RGB")
                if image.mode != "RGB"
                else image
            )
        ),
        T.Resize(
            (input_size, input_size),
            interpolation=InterpolationMode.BICUBIC,
        ),
        T.ToTensor(),
        T.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])


def _internvl_find_closest_aspect_ratio(
    aspect_ratio,
    target_ratios,
    width,
    height,
    image_size,
):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height

    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(
            aspect_ratio - target_aspect_ratio
        )

        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio

        elif ratio_diff == best_ratio_diff:
            if (
                area
                > 0.5 * image_size * image_size
                * ratio[0] * ratio[1]
            ):
                best_ratio = ratio

    return best_ratio


def _internvl_dynamic_preprocess(
    image,
    min_num=1,
    max_num=12,
    image_size=448,
    use_thumbnail=True,
):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = {
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    }

    target_ratios = sorted(
        target_ratios,
        key=lambda ratio: ratio[0] * ratio[1],
    )

    target_aspect_ratio = (
        _internvl_find_closest_aspect_ratio(
            aspect_ratio,
            target_ratios,
            orig_width,
            orig_height,
            image_size,
        )
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = (
        target_aspect_ratio[0]
        * target_aspect_ratio[1]
    )

    resized_image = image.resize(
        (target_width, target_height),
        Image.BICUBIC,
    )

    processed_images = []
    tiles_per_row = target_width // image_size

    for i in range(blocks):
        box = (
            (i % tiles_per_row) * image_size,
            (i // tiles_per_row) * image_size,
            ((i % tiles_per_row) + 1) * image_size,
            ((i // tiles_per_row) + 1) * image_size,
        )

        processed_images.append(
            resized_image.crop(box)
        )

    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(
            image.resize(
                (image_size, image_size),
                Image.BICUBIC,
            )
        )

    return processed_images


def _internvl_load_image_tensor(
    image_obj,
    input_size=448,
    max_num=12,
):
    if isinstance(image_obj, str):
        image = Image.open(image_obj).convert("RGB")
    elif isinstance(image_obj, Image.Image):
        image = image_obj.convert("RGB")
    else:
        raise TypeError(
            f"Unsupported InternVL image type: {type(image_obj)}"
        )

    transform = _internvl_build_transform(
        input_size=input_size
    )

    image_tiles = _internvl_dynamic_preprocess(
        image,
        image_size=input_size,
        use_thumbnail=True,
        max_num=max_num,
    )

    return torch.stack(
        [transform(tile) for tile in image_tiles],
        dim=0,
    )


def _internvl_flatten_content(content):
    if isinstance(content, str):
        return content, []

    text_parts = []
    images = []

    for item in content:
        item_type = item.get("type")

        if item_type == "text":
            text = item.get("text", "")
            if text:
                text_parts.append(text)

        elif item_type == "image":
            images.append(item.get("image"))
            text_parts.append("<image>")

    rendered = ""

    for part in text_parts:
        if part == "<image>":
            if rendered and not rendered.endswith("\n"):
                rendered += "\n"

            rendered += "<image>\n"

        else:
            rendered += part

            if part and not part.endswith("\n"):
                rendered += "\n"

    return rendered.rstrip(), images


def _internvl_build_query_and_pixels(
    conversation,
    model,
    tokenizer,
    max_num=12,):
        
    if not hasattr(model, "conv_template"):
        raise AttributeError(
            "InternVL model is missing conv_template."
        )

    template = model.conv_template.copy()
    template.messages = []
    template.system_message = getattr(
        model,
        "system_message",
        template.system_message,
    )

    rendered_turns = []
    collected_images = []

    for message in conversation:
        role = message.get("role", "user")
        content = message.get("content", "")

        rendered_text, images = (
            _internvl_flatten_content(content)
        )

        collected_images.extend(images)

        if role == "system":
            if rendered_text:
                if template.system_message:
                    template.system_message = (
                        template.system_message.rstrip()
                        + "\n"
                        + rendered_text
                    )
                else:
                    template.system_message = rendered_text

            continue

        if role == "assistant":
            template_role = template.roles[1]
        else:
            template_role = template.roles[0]

        rendered_turns.append(
            (template_role, rendered_text)
        )

    assistant_prefix = None

    if (
        rendered_turns
        and rendered_turns[-1][0] == template.roles[1]
    ):
        assistant_prefix = rendered_turns[-1][1] or ""
        rendered_turns = rendered_turns[:-1]

    for role, message in rendered_turns:
        template.append_message(role, message)

    template.append_message(template.roles[1], None)
    query = template.get_prompt()

    if assistant_prefix:
        query += assistant_prefix

    if collected_images:
        pixel_values_list = [
            _internvl_load_image_tensor(
                image,
                input_size=448,
                max_num=max_num,
            )
            for image in collected_images
        ]

        num_patches_list = [
            values.shape[0]
            for values in pixel_values_list
        ]

        pixel_values = torch.cat(
            pixel_values_list,
            dim=0,
        )

    else:
        pixel_values = None
        num_patches_list = []

    model.img_context_token_id = (
        tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    )

    for num_patches in num_patches_list:
        image_tokens = (
            "<img>"
            + (
                "<IMG_CONTEXT>"
                * model.num_image_token
                * num_patches
            )
            + "</img>"
        )

        query = query.replace(
            "<image>",
            image_tokens,
            1,
        )

    eos_token_id = tokenizer.convert_tokens_to_ids(
        template.sep.strip()
    )

    return (
        query,
        pixel_values,
        num_patches_list,
        eos_token_id,
        template,
    )


def _internvl_generate_one(
    conversation,
    model,
    tokenizer,
    max_tokens,
    generation_kwargs,
):
    query, pixel_values, _, eos_token_id, template = (
        _internvl_build_query_and_pixels(
            conversation,
            model,
            tokenizer,
        )
    )

    text_device = _get_module_device(
        model.language_model.get_input_embeddings()
    )

    vision_device = (
        _get_module_device(model.vision_model)
        if hasattr(model, "vision_model")
        else text_device
    )

    vision_dtype = (
        _get_module_dtype(model.vision_model)
        if hasattr(model, "vision_model")
        else _get_module_dtype(model)
    )

    model_inputs = tokenizer(
        query,
        return_tensors="pt",
    )

    input_ids = model_inputs["input_ids"].to(text_device)
    attention_mask = model_inputs["attention_mask"].to(
        text_device
    )

    if pixel_values is not None:
        pixel_values = pixel_values.to(
            device=vision_device,
            dtype=vision_dtype,
        )

    gen_kwargs = {
        "max_new_tokens": max_tokens,
        **generation_kwargs,
    }

    gen_kwargs.setdefault(
        "eos_token_id",
        eos_token_id,
    )

    with torch.inference_mode():
        outputs = model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            **gen_kwargs,
        )

    response = tokenizer.batch_decode(
        outputs,
        skip_special_tokens=True,
    )[0]

    return response.split(
        template.sep.strip()
    )[0].strip()


def _internvl_yes_no_one(
    conversation,
    model,
    tokenizer,
):
    query, pixel_values, _, _, _ = (
        _internvl_build_query_and_pixels(
            conversation,
            model,
            tokenizer,
        )
    )

    text_device = _get_module_device(
        model.language_model.get_input_embeddings()
    )

    vision_device = (
        _get_module_device(model.vision_model)
        if hasattr(model, "vision_model")
        else text_device
    )

    vision_dtype = (
        _get_module_dtype(model.vision_model)
        if hasattr(model, "vision_model")
        else _get_module_dtype(model)
    )

    model_inputs = tokenizer(
        query,
        return_tensors="pt",
    )

    input_ids = model_inputs["input_ids"].to(text_device)
    attention_mask = model_inputs["attention_mask"].to(
        text_device
    )

    with torch.inference_mode():
        input_embeds = (
            model.language_model
            .get_input_embeddings()(input_ids)
            .clone()
        )

        if pixel_values is not None:
            pixel_values = pixel_values.to(
                device=vision_device,
                dtype=vision_dtype,
            )

            vision_embeds = model.extract_feature(
                pixel_values
            )

            batch_size, seq_len, hidden = (
                input_embeds.shape
            )

            flat_embeds = input_embeds.reshape(
                batch_size * seq_len,
                hidden,
            )
            flat_ids = input_ids.reshape(
                batch_size * seq_len
            )

            selected = (
                flat_ids == model.img_context_token_id
            )

            if selected.sum() == 0:
                raise RuntimeError(
                    "InternVL input has images but no IMG_CONTEXT tokens."
                )

            flat_embeds[selected] = (
                vision_embeds.reshape(-1, hidden)
                .to(flat_embeds.device)
            )

            input_embeds = flat_embeds.reshape(
                batch_size,
                seq_len,
                hidden,
            )

        outputs = model.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            return_dict=True,
        )

        next_token_logits = outputs.logits[:, -1, :]

    if (
        getattr(tokenizer, "yes_token_id", None) is not None
        and getattr(tokenizer, "no_token_id", None) is not None
    ):
        yes_score = next_token_logits[
            :, tokenizer.yes_token_id
        ]
        no_score = next_token_logits[
            :, tokenizer.no_token_id
        ]

        probabilities = F.softmax(
            torch.stack(
                [no_score, yes_score],
                dim=-1,
            ),
            dim=-1,
        )

        yes_probability = float(
            probabilities[:, 1].cpu().item()
        )

    else:
        raise RuntimeError(
            "Cannot calculate InternVL probability: "
            "missing Yes/No token IDs."
        )
    
    if not np.isfinite(yes_probability):
        raise RuntimeError(
            "InternVL probability is NaN or infinity."
        )

    top_token_id = int(
        torch.argmax(
            next_token_logits,
            dim=-1,
        ).item()
    )

    top_text = tokenizer.decode(
        [top_token_id],
        skip_special_tokens=True,
    ).strip()

    return top_text, yes_probability


# Model loading

def get_model_and_processor(args):
    """AgentRx model and processor loading."""

    model_id = args.model_id

    if model_id in MODEL_CACHE:
        return MODEL_CACHE[model_id]

    print(f"Initializing model: {model_id}")

    token = os.getenv("HUGGING_FACE_HUB_TOKEN")

    load_kwargs = {
        "token": token,
        "device_map": "auto",
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
        "torch_dtype": (
            torch.bfloat16
            if (
                torch.cuda.is_available()
                and torch.cuda.is_bf16_supported()
            )
            else torch.float16
        ),
    }

    if "InternVL" in model_id:
        processor = AutoTokenizer.from_pretrained(
            model_id,
            token=token,
            trust_remote_code=True,
            use_fast=False,
        )

        processor.padding_side = "left"

        if processor.pad_token is None:
            processor.pad_token = processor.eos_token

    elif "Qwen" in model_id:
        processor = AutoProcessor.from_pretrained(
            model_id,
            token=token,
        )

        if hasattr(processor, "tokenizer"):
            processor.tokenizer.padding_side = "left"
            processor.tokenizer.pad_token_id = (
                processor.tokenizer.eos_token_id
            )

    else:
        processor = AutoProcessor.from_pretrained(
            model_id,
            token=token,
            trust_remote_code=True,
        )

    if "medgemma" in model_id.lower():
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            **load_kwargs,
        )

    elif "Qwen" in model_id:
        try:
            from transformers import (
                Qwen2_5_VLForConditionalGeneration,
            )

            model = (
                Qwen2_5_VLForConditionalGeneration
                .from_pretrained(
                    model_id,
                    **load_kwargs,
                )
            )

        except ImportError:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                **load_kwargs,
            )

    elif "InternVL" in model_id:
        internvl_kwargs = load_kwargs.copy()
        internvl_kwargs.pop("device_map", None)
        internvl_kwargs["use_flash_attn"] = True

        device_map = _build_internvl_device_map(
            model_id
        )

        if device_map is not None:
            internvl_kwargs["device_map"] = device_map

        model = AutoModel.from_pretrained(
            model_id,
            **internvl_kwargs,
        )

        if (
            device_map is None
            and torch.cuda.is_available()
        ):
            model = model.cuda()

        if hasattr(model, "language_model"):
            language_model = model.language_model
            language_class = language_model.__class__

            if not issubclass(
                language_class,
                GenerationMixin,
            ):
                language_class.__bases__ = (
                    GenerationMixin,
                ) + tuple(
                    base
                    for base in language_class.__bases__
                    if base is not GenerationMixin
                )

            if (
                not hasattr(
                    language_model,
                    "generation_config",
                )
                or language_model.generation_config is None
            ):
                language_model.generation_config = (
                    GenerationConfig.from_model_config(
                        language_model.config
                    )
                )

            if not hasattr(language_model, "generate"):
                raise AttributeError(
                    "InternVL language model has no generate() method."
                )

        model.img_context_token_id = (
            processor.convert_tokens_to_ids(
                "<IMG_CONTEXT>"
            )
        )

    elif "Phi-4" in model_id:
        config = AutoConfig.from_pretrained(
            model_id,
            trust_remote_code=True,
            token=token,
        )

        config.attn_implementation = "eager"

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            config=config,
            **load_kwargs,
        )

    elif "Ovis" in model_id:
        ovis_kwargs = load_kwargs.copy()
        ovis_kwargs.pop("device_map", None)

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            **ovis_kwargs,
        ).to("cuda")

    elif "llava" in model_id.lower():
        from transformers import (
            LlavaForConditionalGeneration,
        )

        model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            **load_kwargs,
        )

    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                **load_kwargs,
            )
        except Exception as error:
            if is_oom_error(error):
                raise
            model = AutoModel.from_pretrained(
                model_id,
                **load_kwargs,
            )

    model.eval()

    try:
        model.model_id = model_id
    except Exception as error:
        if is_oom_error(error):
            raise
        pass

    try:
        tokenizer = getattr(
            processor,
            "tokenizer",
            processor,
        )

        yes_candidates = [
            "Yes", " Yes", "yes", " yes",
        ]
        no_candidates = [
            "No", " No", "no", " no",
        ]

        yes_id = None
        no_id = None

        for candidate in yes_candidates:
            ids = tokenizer.encode(
                candidate,
                add_special_tokens=False,
            )

            if len(ids) == 1:
                yes_id = ids[0]
                break

        for candidate in no_candidates:
            ids = tokenizer.encode(
                candidate,
                add_special_tokens=False,
            )

            if len(ids) == 1:
                no_id = ids[0]
                break

        if yes_id is None:
            yes_id = tokenizer.encode(
                "Yes",
                add_special_tokens=False,
            )[0]

        if no_id is None:
            no_id = tokenizer.encode(
                "No",
                add_special_tokens=False,
            )[0]

        processor.yes_token_id = yes_id
        processor.no_token_id = no_id

        print(
            f"Canonical token IDs: "
            f"Yes={yes_id}, No={no_id}"
        )

    except Exception as error:
        raise RuntimeError(
            "Failed to configure canonical Yes/No token IDs."
        ) from error

    MODEL_CACHE[model_id] = (model, processor)

    return model, processor

    
def _ensure_c_compiler():
    """Ensure Triton can find a working C compiler on minimal HPC compute nodes."""
    if os.environ.get("CC"):
        return
    import shutil
    if shutil.which("gcc") or shutil.which("clang"):
        return
    for candidate in (
        "/share/apps/NYUAD5/gcc/9.2.0/bin/gcc",
        "/share/apps/NYUAD5/gcc/11.5.0/bin/gcc",
        "/share/apps/NYUAD5/gcc/12.2.0/bin/gcc",
        "/share/apps/NYUAD5/gcc/13.2.0/bin/gcc",
        "/share/apps/NYUAD5/gcc/15.2.0/bin/gcc",
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            os.environ["CC"] = candidate
            return


def load_backbone(args):
    """Entry point used by main.py."""
    _ensure_c_compiler()
    card = getattr(args, "resolved_system_card", {})

    native_text = (args.model_id in CONTINUOUS_MODELS
                   and card.get("execution_mode") not in {"latent", "latent_mas_paper"}
                   and card.get("communication") != "latent")
    if card.get("execution_mode") == "communication_vectors" or native_text:
        return load_continuous_backbone(args)

    if (
        card.get("execution_mode") in {"latent", "latent_mas_paper"}
        or card.get("communication") == "latent"
    ):
        return load_vector_backbone(args)

    return get_model_and_processor(args)


# Input preparation

def _prepare_inputs_for_vlm(
    prompts,
    processor,
    device,
    model_id,
):
    model_id_lower = (model_id or "").lower()

    is_qwen = "qwen" in model_id_lower
    is_ovis = "ovis" in model_id_lower
    is_medgemma = "medgemma" in model_id_lower
    is_llava = "llava" in model_id_lower

    if is_medgemma:
        batch_inputs = [
            processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            for conversation in prompts
        ]

        if len(batch_inputs) == 1:
            return {
                key: value.to(device)
                for key, value in batch_inputs[0].items()
            }

        padded = processor.tokenizer.pad(
            {
                "input_ids": [
                    item["input_ids"][0]
                    for item in batch_inputs
                ],
                "attention_mask": [
                    item["attention_mask"][0]
                    for item in batch_inputs
                ],
            },
            padding=True,
            return_tensors="pt",
        )

        inputs = {
            "input_ids": padded["input_ids"].to(device),
            "attention_mask": (
                padded["attention_mask"].to(device)
            ),
        }

        has_images = [
            "pixel_values" in item
            for item in batch_inputs
        ]

        if all(has_images):
            inputs["pixel_values"] = torch.cat(
                [
                    item["pixel_values"]
                    for item in batch_inputs
                ],
                dim=0,
            ).to(device)

        elif any(has_images):
            inputs["pixel_values_list"] = [
                (
                    item["pixel_values"].to(device)
                    if "pixel_values" in item
                    else None
                )
                for item in batch_inputs
            ]

        return inputs

    elif is_llava:
        prompt_texts = []
        images_grouped = []

        for conversation in prompts:
            try:
                prompt = (
                    processor.tokenizer.apply_chat_template(
                        conversation,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )

            except Exception as error:
                if is_oom_error(error):
                    raise
                try:
                    if hasattr(
                        processor,
                        "apply_chat_template",
                    ):
                        prompt = (
                            processor.apply_chat_template(
                                conversation,
                                tokenize=False,
                                add_generation_prompt=True,
                            )
                        )
                    else:
                        prompt = str(conversation)

                except Exception as error:
                    if is_oom_error(error):
                        raise
                    prompt = str(conversation)

            prompt_texts.append(prompt)

            images = [
                item["image"]
                for message in conversation
                if isinstance(
                    message.get("content"),
                    list,
                )
                for item in message["content"]
                if (
                    item.get("type") == "image"
                    and item.get("image") is not None
                )
            ]

            images_grouped.append(
                images if images else None
            )

        images = (
            images_grouped
            if any(
                item is not None
                for item in images_grouped
            )
            else None
        )

        return processor(
            text=prompt_texts,
            images=images,
            return_tensors="pt",
            padding=True,
        ).to(device)

    elif is_qwen:
        try:
            from qwen_vl_utils import (
                process_vision_info,
            )

            texts = [
                processor.apply_chat_template(
                    conversation,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for conversation in prompts
            ]

            image_inputs, video_inputs = (
                process_vision_info(prompts)
            )

            return processor(
                text=texts,
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(device)

        except ImportError:
            pass

    elif is_ovis:
        formatted_texts = []
        batch_pixel_values = [None] * len(prompts)

        for index, conversation in enumerate(prompts):
            flattened_conversation = []
            patient_images = []

            for message in conversation:
                if isinstance(
                    message["content"],
                    list,
                ):
                    text = ""
                    image_count = 0

                    for item in message["content"]:
                        if item["type"] == "text":
                            text += item["text"]

                        elif item["type"] == "image":
                            patient_images.append(
                                item["image"]
                            )
                            image_count += 1

                    if (
                        image_count > 0
                        and "<image>" not in text
                    ):
                        text = (
                            "<image>\n" * image_count
                        ) + text

                    flattened_conversation.append({
                        "role": message["role"],
                        "content": text,
                    })

                else:
                    flattened_conversation.append(
                        message
                    )

            tokenizer = getattr(
                processor,
                "tokenizer",
                processor,
            )

            formatted_texts.append(
                tokenizer.apply_chat_template(
                    flattened_conversation,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

            if patient_images:
                processed = processor.image_processor(
                    images=patient_images,
                    return_tensors="pt",
                )

                batch_pixel_values[index] = (
                    processed.pixel_values.to(device)
                )

        inputs = processor(
            text=formatted_texts,
            return_tensors="pt",
            padding=True,
        ).to(device)

        inputs["pixel_values"] = batch_pixel_values

        return inputs

    else:
        formatted_texts = []
        all_images = []

        for conversation in prompts:
            flattened_conversation = []

            for message in conversation:
                if isinstance(
                    message["content"],
                    list,
                ):
                    text = ""
                    image_count = 0

                    for item in message["content"]:
                        if item["type"] == "text":
                            text += item["text"]

                        elif item["type"] == "image":
                            all_images.append(
                                item["image"]
                            )
                            image_count += 1

                    if (
                        image_count > 0
                        and "<image>" not in text
                    ):
                        text = (
                            "<image>\n" * image_count
                        ) + text

                    flattened_conversation.append({
                        "role": message["role"],
                        "content": text,
                    })

                else:
                    flattened_conversation.append(
                        message
                    )

            tokenizer = getattr(
                processor,
                "tokenizer",
                processor,
            )

            formatted_texts.append(
                tokenizer.apply_chat_template(
                    flattened_conversation,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        inputs = processor(
            text=formatted_texts,
            return_tensors="pt",
            padding=True,
        )

        if (
            all_images
            and hasattr(processor, "image_processor")
        ):
            image_inputs = processor.image_processor(
                images=all_images,
                return_tensors="pt",
            )

            inputs["pixel_values"] = (
                image_inputs.pixel_values
            )

        return inputs.to(device)


# Generation

def generate_response(
    prompts,
    model,
    processor,
    max_tokens,
    **generation_kwargs,
):
    model_id = getattr(model, "model_id", "") or ""

    if getattr(model, "_native_continuous_api", False):
        bridge = ContinuousBackbone(model, processor)
        inputs, images = bridge.prepare(prompts)
        bridge.check_length(inputs["input_ids"].shape[1] + max_tokens)
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=max_tokens, **generation_kwargs)
        _record_native_generation_usage(model, bridge, inputs, images, outputs)
        return processor.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    if _is_internvl_model(model_id):
        return [
            _internvl_generate_one(
                conversation,
                model,
                processor,
                max_tokens,
                generation_kwargs,
            )
            for conversation in prompts
        ]

    inputs = _prepare_inputs_for_vlm(
        prompts,
        processor,
        model.device,
        model_id=model_id,
    )

    inputs.pop("pixel_values_list", None)

    input_ids = inputs.get("input_ids")
    attention_mask = inputs.get("attention_mask")
    pixel_values = inputs.get("pixel_values")
    image_grid_thw = inputs.get("image_grid_thw")

    model_name = model.__class__.__name__

    try:
        with torch.inference_mode():
            if "medgemma" in model_id:
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    **generation_kwargs,
                )

                input_lengths = (
                    inputs["attention_mask"]
                    .sum(dim=1)
                    .tolist()
                )

                return [
                    processor.decode(
                        outputs[index][int(length):],
                        skip_special_tokens=True,
                    )
                    for index, length in enumerate(
                        input_lengths
                    )
                ]

            elif "Ovis" in model_name:
                gen_args = {
                    "inputs": input_ids,
                    "attention_mask": attention_mask,
                    "max_new_tokens": max_tokens,
                    **generation_kwargs,
                }

                gen_args["pixel_values"] = (
                    pixel_values
                    if pixel_values is not None
                    else [None] * input_ids.shape[0]
                )

                outputs = model.generate(**gen_args)

            else:
                gen_args = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "max_new_tokens": max_tokens,
                    **generation_kwargs,
                }

                if pixel_values is not None:
                    gen_args["pixel_values"] = (
                        pixel_values
                    )

                    if image_grid_thw is not None:
                        gen_args["image_grid_thw"] = (
                            image_grid_thw
                        )

                outputs = model.generate(**gen_args)

    except RuntimeError as error:
        message = str(error).lower()

        if (
            "out of memory" in message
            or "cuda error" in message
        ):
            torch.cuda.empty_cache()
            gc.collect()

        raise

    input_length = inputs["input_ids"].shape[1]

    return processor.batch_decode(
        outputs[:, input_length:],
        skip_special_tokens=True,
    )


# Binary probability scoring

def generate_yes_no_probability(
    prompts,
    model,
    processor,
    max_tokens=1,
):
    model_id = getattr(model, "model_id", "") or ""

    if getattr(model, "_native_continuous_api", False):
        bridge = ContinuousBackbone(model, processor)
        with torch.inference_mode():
            result = bridge.forward(prompts, [{} for _ in prompts])
            logits = result["answer_logits"]
            probabilities = logits[:, [bridge.no_id, bridge.yes_id]].float().softmax(-1)[:, 1]
        model._last_native_usage = [{"input_positions": row["input_tokens"], "generated_text_tokens": 0,
            "generated_positions": 0, "latent_positions": 0, "input_images": row["input_images"]} for row in result["counts"]]
        decoded = bridge.tokenizer.batch_decode(logits.argmax(-1)[:, None], skip_special_tokens=True)
        return [value.strip() for value in decoded], probabilities.float().cpu().numpy()

    if _is_internvl_model(model_id):
        results = [
            _internvl_yes_no_one(
                conversation,
                model,
                processor,
            )
            for conversation in prompts
        ]

        return (
            [result[0] for result in results],
            np.asarray(
                [result[1] for result in results],
                dtype=np.float32,
            ),
        )

    inputs = _prepare_inputs_for_vlm(
        prompts,
        processor,
        model.device,
        model_id=model_id,
    )

    input_ids = inputs.get("input_ids")
    attention_mask = inputs.get("attention_mask")
    pixel_values = inputs.get("pixel_values")

    model_name = model.__class__.__name__

    try:
        with torch.inference_mode():
            if "Ovis" in model_name:
                forward_args = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": None,
                    "pixel_values": (
                        pixel_values
                        if pixel_values is not None
                        else [None] * input_ids.shape[0]
                    ),
                }

                outputs = model(**forward_args)

            else:
                if pixel_values is not None:
                    inputs["pixel_values"] = (
                        pixel_values
                    )

                outputs = model(**inputs)

            next_token_logits = (
                outputs.logits[:, -1, :]
            )

    except RuntimeError as error:
        message = str(error).lower()

        if (
            "out of memory" in message
            or "cuda error" in message
        ):
            torch.cuda.empty_cache()
            gc.collect()

        raise

    if (
        getattr(processor, "yes_token_id", None) is None
        or getattr(processor, "no_token_id", None) is None
    ):
        raise RuntimeError(
            "Cannot calculate probability: missing Yes/No token IDs."
        )
    
    yes_score = next_token_logits[:, processor.yes_token_id]
    no_score = next_token_logits[:, processor.no_token_id]
    
    probabilities = F.softmax(
        torch.stack([no_score, yes_score], dim=1),
        dim=-1,
    )
    
    yes_probabilities = (
        probabilities[:, 1].cpu().float().numpy()
    )
    
    if not np.isfinite(yes_probabilities).all():
        raise RuntimeError(
            "Probability scoring returned NaN or infinity."
        )

    top_tokens = torch.argmax(
        next_token_logits,
        dim=-1,
    )

    try:
        tokenizer = getattr(
            processor,
            "tokenizer",
            processor,
        )

        decoded_texts = tokenizer.batch_decode(
            top_tokens.unsqueeze(-1),
            skip_special_tokens=True,
        )

    except Exception as error:
        if is_oom_error(error):
            raise
        decoded_texts = ["N/A"] * len(prompts)

    return (
        [text.strip() for text in decoded_texts],
        yes_probabilities,
    )


# Separate vector backend. The original text helpers above are unchanged.
def load_vector_backbone(args):
    if "qwen2.5-vl" not in args.model_id.lower():
        raise ValueError("Vector mode currently supports Qwen2.5-VL checkpoints.")
    from transformers import Qwen2_5_VLForConditionalGeneration
    dtype = args.dtype
    if dtype == "auto":
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    else:
        dtype = getattr(torch, dtype, None)
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("dtype must be auto, float16, bfloat16 or float32.")
    options = dict(revision=args.model_revision, trust_remote_code=args.trust_remote_code,
                   token=os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN"))
    processor = AutoProcessor.from_pretrained(args.processor_id or args.model_id, **options)
    model_options = dict(options, torch_dtype=dtype, device_map=args.device_map,
                         low_cpu_mem_usage=True)
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        model_options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type=args.quantization_type,
            bnb_4bit_use_double_quant=args.double_quant, bnb_4bit_compute_dtype=dtype)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_id, **model_options)
    model.eval().requires_grad_(False)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    for word, attribute in (("Yes", "yes_token_id"), ("No", "no_token_id")):
        ids = processor.tokenizer.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Vector scoring requires a single token for {word!r}.")
        setattr(processor, attribute, ids[0])
    return model, processor


class VectorBackbone:
    """Qwen adapter: cached contextual evidence, differentiable agent passes.

    Supports the decoder layouts used by Transformers 4.53 and 4.57. Evidence
    encoding uses no_grad; agent forwards MUST keep autograd enabled in training.
    No generated token or string is used as an intermediate training message.
    """
    protocol = "qwen_contextual_pieces_vectors_v1"

    def __init__(self, model, processor, checkpointing=False):
        self.model, self.processor = model, processor
        self.tokenizer = processor.tokenizer
        core = model.model
        self.decoder = getattr(core, "language_model", core)
        self.visual = getattr(model, "visual", None) or getattr(core, "visual", None)
        self.embedding = model.get_input_embeddings()
        self.head = model.get_output_embeddings()
        self.device, self.dtype = self.embedding.weight.device, self.embedding.weight.dtype
        self.width = self.embedding.weight.shape[1]
        self.checkpointing = checkpointing
        config = getattr(model.config, "text_config", model.config)
        self.context_limit = getattr(config, "max_position_embeddings", None)
        self.model.eval().requires_grad_(False)

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def embed(self, text):
        ids = torch.tensor(self.ids(text), device=self.device, dtype=torch.long)
        return self.embedding(ids).detach()

    def provenance(self):
        return {"protocol": self.protocol,
            "model_id": getattr(self.model.config, "_name_or_path", None),
            "resolved_revision": getattr(self.model.config, "_commit_hash", None),
            "width": self.width, "dtype": str(self.dtype),
            "transformers_version": __import__("transformers").__version__}

    def _check_length(self, length):
        if self.context_limit and length > self.context_limit:
            raise RuntimeError(f"Input has {length} tokens, exceeding the backbone's "
                f"{self.context_limit} positions. Input was not truncated.")

    def encode_evidence(self, patient, pieces):
        """One frozen full-record pass, then source-span pooling, no truncation."""
        import time
        started = time.perf_counter()
        ids = self.ids("<|im_start|>system\nYou are a clinical reasoning agent.<|im_end|>\n"
                       "<|im_start|>user\nPatient evidence:\n")
        metadata, spans = [], []
        for piece in pieces:
            tokens = self.ids(piece["text"] + "\n")
            if tokens:
                start = len(ids)
                ids.extend(tokens)
                spans.append((start, len(ids)))
                metadata.append({k: v for k, v in piece.items() if k != "text"})
        image_features, grid, image_start = None, None, None
        if patient.get("pil_image") is not None and "cxr" in patient["available_modalities"]:
            image_inputs = self.processor.image_processor(images=[patient["pil_image"]], return_tensors="pt")
            grid = image_inputs["image_grid_thw"].to(self.device)
            pixels = image_inputs["pixel_values"].to(device=self.device,
                dtype=next(self.visual.parameters()).dtype)
            with torch.no_grad():
                image_features = self.visual(pixels, grid_thw=grid)
            if not isinstance(image_features, torch.Tensor):
                if isinstance(image_features, (tuple, list)):
                    image_features = image_features[0]
                elif isinstance(getattr(image_features, "pooler_output", None), torch.Tensor):
                    image_features = image_features.pooler_output
                else:
                    raise RuntimeError("Unsupported Qwen vision output; expected merged visual-token features.")
            if image_features.ndim != 2 or image_features.shape[-1] != self.width:
                raise RuntimeError("Qwen visual features do not match the language embedding width.")
            ids.extend(self.ids("Chest image:\n"))
            ids.append(self.model.config.vision_start_token_id)
            image_start = len(ids)
            count = image_features.shape[0]
            ids.extend([self.model.config.image_token_id] * count)
            ids.append(self.model.config.vision_end_token_id)
            merge = self.model.config.vision_config.spatial_merge_size
            t, h, w = (int(x) for x in grid[0].tolist())
            hh, ww = h // merge, w // merge
            if count != t * hh * ww:
                raise RuntimeError("Merged visual tokens cannot be mapped to their image grid.")
            for index in range(count):
                spans.append((image_start + index, image_start + index + 1))
                metadata.append({"id": f"cxr:{index}", "modality": "cxr",
                    "section": ["Chest image"], "visual_index": index,
                    "original_size": list(patient["pil_image"].size),
                    "grid": [t, hh, ww], "location": [index // (hh * ww),
                    (index % (hh * ww)) // ww, index % ww], "merged_patch_size": merge})
        if not spans:
            # Empty records still have a valid task-only representation.
            start = len(ids)
            ids.extend(self.ids("No modality content was supplied.\n"))
            spans.append((start, len(ids)))
            metadata.append({"id": "empty", "modality": "empty", "section": []})
        ids.extend(self.ids("<|im_end|>\n"))
        self._check_length(len(ids))
        token_ids = torch.tensor([ids], device=self.device, dtype=torch.long)
        mask = torch.ones_like(token_ids)
        with torch.no_grad():
            embedded = self.embedding(token_ids)
            if image_features is not None:
                embedded[:, image_start:image_start + len(image_features)] = image_features.to(embedded)
            rope_owner = self.model if hasattr(self.model, "get_rope_index") else self.model.model
            if grid is not None:
                positions, _ = rope_owner.get_rope_index(input_ids=token_ids,
                    image_grid_thw=grid, attention_mask=mask)
            else:
                positions = torch.arange(len(ids), device=self.device)[None, None].expand(3, 1, -1)
            states = self.decoder(inputs_embeds=embedded, attention_mask=mask,
                position_ids=positions, use_cache=False, return_dict=True).last_hidden_state[0]
            features = torch.stack([states[left:right].float().mean(0) for left, right in spans])
        if not torch.isfinite(features).all():
            raise RuntimeError("Nonfinite frozen evidence features.")
        return {"features": features.cpu().half(), "pieces": metadata,
                "input_tokens": len(ids), "input_truncated": False,
                "encoding_seconds": time.perf_counter() - started}

    def reason(self, views, memories, requests, replies, summaries, readout, task,
               availability, generic_messages=False):
        """Batch agents and stays in one decoder call at each depth level."""
        sequence, read_positions = [], []
        for i in range(len(views)):
            parts = [self.embed("<|im_start|>system\nYou are a clinical reasoning agent. "
                "Make an assessment based on the information provided.<|im_end|>\n"
                f"<|im_start|>user\nTask: {task}\n{availability[i]}\nPatient evidence:\n"),
                views[i]]
            if len(memories[i]):
                parts.extend([self.embed("\nYour previous state:\n"), memories[i]])
            if len(requests[i]):
                parts.extend([self.embed("\nIncoming requests:\n"), requests[i]])
            if len(replies[i]):
                parts.extend([self.embed("\nIncoming replies:\n"), replies[i]])
            if len(summaries[i]):
                title = "\nIncoming messages:\n" if generic_messages else "\nIncoming summaries:\n"
                parts.extend([self.embed(title), summaries[i]])
            parts.append(self.embed("\nAssess the evidence and received messages:\n"))
            start = sum(p.shape[0] for p in parts)
            parts.extend([readout[i], self.embed(f"\n{task} Answer Yes/No.<|im_end|>\n<|im_start|>assistant\n")])
            sequence.append(torch.cat([p.to(device=self.device, dtype=self.dtype) for p in parts]))
            read_positions.append(list(range(start, start + readout.shape[1])))
        length = max(len(s) for s in sequence)
        self._check_length(length)
        embeddings, masks, locations = [], [], []
        for s, pos in zip(sequence, read_positions):
            pad = length - len(s)
            embeddings.append(F.pad(s, (0, 0, pad, 0)))
            masks.append([0] * pad + [1] * len(s))
            locations.append([p + pad for p in pos])
        embeddings = torch.stack(embeddings)
        masks = torch.tensor(masks, device=self.device, dtype=torch.long)
        locations = torch.tensor(locations, device=self.device, dtype=torch.long)
        positions = (masks.cumsum(-1) - 1).clamp_min(0)[None].expand(3, -1, -1)

        def forward(inputs):
            states = self.decoder(inputs_embeds=inputs, attention_mask=masks,
                position_ids=positions, use_cache=False, return_dict=True).last_hidden_state
            indices = locations.to(states.device)[..., None].expand(-1, -1, states.shape[-1])
            messages = states.gather(1, indices).to(self.device).float()
            last = states[:, -1].to(self.head.weight.device)
            # Only two output rows are needed; never materialise full vocabulary logits.
            selected = torch.tensor([self.processor.no_token_id, self.processor.yes_token_id],
                                    device=self.head.weight.device)
            weight = self.head.weight.index_select(0, selected)
            bias = self.head.bias.index_select(0, selected) if self.head.bias is not None else None
            log_probs = F.log_softmax(F.linear(last, weight, bias).float(), -1).to(self.device)
            return messages, log_probs

        if self.checkpointing and torch.is_grad_enabled() and embeddings.requires_grad:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(forward, embeddings, use_reentrant=False)
        return forward(embeddings)

    @torch.no_grad()
    def nearest_tokens(self, vectors):
        """Euclidean nearest-input-token rendering, not a faithful explanation."""
        vectors = vectors.to(self.embedding.weight.device).float()
        best_dist = torch.full((len(vectors),), float("inf"), device=vectors.device)
        best_ids = torch.zeros(len(vectors), dtype=torch.long, device=vectors.device)
        for start in range(0, self.embedding.weight.shape[0], 4096):
            words = self.embedding.weight[start:start + 4096].float()
            distance = words.square().sum(-1)[None] - 2 * vectors @ words.T
            value, index = distance.min(-1)
            better = value < best_dist
            best_ids = torch.where(better, index + start, best_ids)
            best_dist = torch.minimum(best_dist, value)
        return self.tokenizer.decode(best_ids.tolist(), skip_special_tokens=False)
    def encode_unimodal_evidence(self, patient, pieces):
        """OG pooling, with a separate frozen language pass for each modality."""
        outputs = []
        for modality in ("ehr", "rr", "ps", "cxr", "dx"):
            if modality not in patient["available_modalities"]:
                continue
            private = {**patient, "available_modalities": [modality]}
            if modality != "cxr":
                private["pil_image"] = None
            outputs.append(self.encode_evidence(private,
                [p for p in pieces if p["modality"] == modality]))
        if not outputs:
            outputs = [self.encode_evidence({**patient, "pil_image": None}, [])]
        return {"features": torch.cat([o["features"] for o in outputs]),
            "pieces": [p for o in outputs for p in o["pieces"]],
            "input_tokens": sum(o["input_tokens"] for o in outputs),
            "input_truncated": False,
            "encoding_seconds": sum(o["encoding_seconds"] for o in outputs),
            "encoding": "separate_modality_contexts_v1"}

    def native_chunks(self, patient, materialize=True):
        """Native text embeddings and one native visual-token chunk, no language pass.

        materialize=False counts positions without a GPU forward. Chunk order is
        observed EHR cells, report sentences, summary sentences, then one image.
        No label field is read. Vision uses Qwen's frozen native vision encoder.
        """
        from data.data_utils import evidence_pieces
        chunks = []
        for piece in evidence_pieces(patient):
            ids = self.ids(piece["text"] + "\n")
            if ids:
                chunks.append({"piece": {k: v for k, v in piece.items() if k != "text"},
                    "tokens": len(ids), "position_extent": len(ids),
                    "vectors": self.embed(piece["text"] + "\n") if materialize else None,
                    "positions": None})
        if "cxr" in patient["available_modalities"] and patient.get("pil_image") is not None:
            image = self.processor.image_processor(images=[patient["pil_image"]], return_tensors="pt")
            grid = image["image_grid_thw"].to(self.device)
            merge = self.model.config.vision_config.spatial_merge_size
            count = int(grid[0].prod().item()) // (merge * merge)
            ids = (self.ids("Chest image:\n") + [self.model.config.vision_start_token_id]
                   + [self.model.config.image_token_id] * count
                   + [self.model.config.vision_end_token_id] + self.ids("\n"))
            token_ids = torch.tensor([ids], device=self.device, dtype=torch.long)
            rope = self.model if hasattr(self.model, "get_rope_index") else self.model.model
            positions, _ = rope.get_rope_index(input_ids=token_ids,
                image_grid_thw=grid, attention_mask=torch.ones_like(token_ids))
            vectors = None
            if materialize:
                with torch.no_grad():
                    pixels = image["pixel_values"].to(device=self.device,
                        dtype=next(self.visual.parameters()).dtype)
                    features = self.visual(pixels, grid_thw=grid)
                    if not isinstance(features, torch.Tensor):
                        features = features[0] if isinstance(features, (tuple, list)) else features.pooler_output
                    if features.shape != (count, self.width):
                        raise RuntimeError("Unexpected native visual-token shape.")
                    vectors = self.embedding(token_ids)[0].detach().clone()
                    first = len(self.ids("Chest image:\n")) + 1
                    vectors[first:first + count] = features.to(vectors)
            chunks.append({"piece": {"id": "cxr:whole", "modality": "cxr", "section": ["Chest image"]},
                "tokens": len(ids), "position_extent": int(positions.max()) + 1,
                "vectors": vectors, "positions": positions[:, 0]})
        return chunks

    def full_pass(self, parts):
        """Differentiable full-sequence language pass. No pooling or new slots.

        Each part is (vectors, optional native 3-axis positions). Forwarded
        contextual states use ordinary sequential positions in the receiver.
        """
        vectors, positions, offset = [], [], 0
        for values, local in parts:
            if not len(values):
                continue
            vectors.append(values.to(device=self.device, dtype=self.dtype))
            if local is None:
                local = torch.arange(len(values), device=self.device)[None].expand(3, -1)
            positions.append(local.to(self.device) + offset)
            offset += int(local.max()) + 1
        inputs = torch.cat(vectors)[None]
        self._check_length(inputs.shape[1])
        self._check_length(offset)
        position_ids = torch.cat(positions, -1)[:, None]
        attention_mask = torch.ones(inputs.shape[:2], device=self.device, dtype=torch.long)

        def forward(values):
            return self.decoder(inputs_embeds=values, attention_mask=attention_mask,
                position_ids=position_ids, use_cache=False, return_dict=True).last_hidden_state[0].to(self.device)
        if self.checkpointing and torch.is_grad_enabled() and inputs.requires_grad:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(forward, inputs, use_reentrant=False)
        return forward(inputs)

    def binary_log_probs(self, final_state):
        ids = torch.tensor([self.processor.no_token_id, self.processor.yes_token_id],
                           device=self.head.weight.device)
        weights = self.head.weight.index_select(0, ids)
        bias = self.head.bias.index_select(0, ids) if self.head.bias is not None else None
        return F.log_softmax(F.linear(final_state.to(weights), weights, bias).float(), -1).to(self.device)

    @torch.no_grad()
    def paper_alignment(self):
        """LatentMAS fixed ridge solution and row-norm target, no learned mapping.

        Accumulate vocabulary rows in blocks to avoid two full FP32 vocabulary
        copies. Algebra: A=(O.T O + 1e-5 I)^(-1) O.T E. O is the output head.
        """
        if hasattr(self, "_paper_alignment"):
            return self._paper_alignment
        print("Computing fixed LatentMAS alignment from Qwen vocabulary weights...", flush=True)
        width, device = self.width, self.device
        gram = torch.zeros(width, width, device=device, dtype=torch.float32)
        rhs = torch.zeros_like(gram)
        norms = torch.zeros((), device=device)
        # FP32 accumulation, with TF32 disabled for the ridge solve inputs.
        previous = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for start in range(0, self.embedding.weight.shape[0], 4096):
                inputs = self.embedding.weight[start:start + 4096].to(device=device, dtype=torch.float32)
                outputs = self.head.weight[start:start + 4096].to(device=device, dtype=torch.float32)
                gram.add_(outputs.T @ outputs)
                rhs.add_(outputs.T @ inputs)
                norms.add_(inputs.norm(dim=-1).sum())
            gram.diagonal().add_(1e-5)
            matrix = torch.linalg.solve(gram, rhs)
            norm = norms / self.embedding.weight.shape[0]
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous
        if not torch.isfinite(matrix).all():
            raise RuntimeError("Nonfinite LatentMAS alignment.")
        self._paper_alignment = matrix, norm
        print("Fixed alignment ready.", flush=True)
        return self._paper_alignment

    def align_paper_state(self, state):
        matrix, norm = self.paper_alignment()
        aligned = state.float().to(matrix.device) @ matrix
        aligned = aligned * (norm / aligned.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        return aligned.to(device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def paper_pass(self, parts, past=None, next_position=0):
        """Append tokens to the complete per-layer KV memory, preserving mRoPE."""
        from transformers.cache_utils import DynamicCache
        past_length = 0 if past is None else past.get_seq_length()
        values, positions, offset = [], [], next_position
        for vectors, local in parts:
            if not len(vectors):
                continue
            values.append(vectors.to(device=self.device, dtype=self.dtype))
            if local is None:
                local = torch.arange(len(vectors), device=self.device)[None].expand(3, -1)
            positions.append(local.to(self.device) + offset)
            offset += int(local.max()) + 1
        embedded = torch.cat(values)[None]
        total = past_length + embedded.shape[1]
        self._check_length(total)
        self._check_length(offset)
        outputs = self.decoder(inputs_embeds=embedded,
            attention_mask=torch.ones((1, total), device=self.device, dtype=torch.long),
            position_ids=torch.cat(positions, -1)[:, None],
            cache_position=torch.arange(past_length, total, device=self.device),
            past_key_values=DynamicCache() if past is None else past,
            use_cache=True, return_dict=True)
        return outputs.last_hidden_state[0, -1], outputs.past_key_values, offset


# New native multimodal path. Legacy Qwen2.5 implementations above stay separate.
# Reviewed native interfaces: HF Transformers modeling_qwen3_5.py and
# modeling_gemma4.py, plus the five publishers' model cards (2026-12-28).
CONTINUOUS_MODELS = {
    "Qwen/Qwen3.5-4B": "qwen3_5",
    "Qwen/Qwen3.5-9B": "qwen3_5",
    "Qwen/Qwen3.5-27B": "qwen3_5",
    "google/medgemma-2-E4B-it": "gemma4",
    "google/medgemma-2-26B-A4B-it": "gemma4",
}


def _continuous_cache_dir(path, model_id):
    """Accept an existing Hub cache or HF_HOME containing its hub directory."""
    from pathlib import Path
    root = Path(path).expanduser().resolve()
    model_directory = "models--" + model_id.replace("/", "--")
    candidates = [candidate for candidate in (root, root / "hub") if (candidate / model_directory).is_dir()]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected exactly one existing cache for {model_id} under {root} or its hub subdirectory; "
                           "no model download or cache change was attempted.")
    return str(candidates[0])


def _ensure_triton_autotuner_threadsafe():
    """Serialize Triton Autotuner.run/warmup per instance for multi-GPU autograd backward."""
    import threading
    try:
        from triton.runtime.autotuner import Autotuner
    except Exception:
        return
    if getattr(Autotuner, "_agenti_threadsafe_patched", False):
        return
    lock_guard = threading.Lock()
    orig_run = Autotuner.run
    orig_warmup = Autotuner.warmup

    def _get_lock(self):
        lock = getattr(self, "_agenti_lock", None)
        if lock is None:
            with lock_guard:
                lock = getattr(self, "_agenti_lock", None)
                if lock is None:
                    lock = threading.RLock()
                    self._agenti_lock = lock
        return lock

    def _safe_run(self, *args, **kwargs):
        with _get_lock(self):
            return orig_run(self, *args, **kwargs)

    def _safe_warmup(self, *args, **kwargs):
        with _get_lock(self):
            return orig_warmup(self, *args, **kwargs)

    Autotuner.run = _safe_run
    Autotuner.warmup = _safe_warmup
    Autotuner._agenti_threadsafe_patched = True


def _ensure_sdpa_mask_aligned():
    """Align CUDA SDPA attention_mask strideM to a multiple of 8 for mem_efficient backward."""
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from transformers.integrations import sdpa_attention
    except Exception:
        return
    orig = ALL_ATTENTION_FUNCTIONS.get("sdpa", sdpa_attention.sdpa_attention_forward)
    if getattr(orig, "_agenti_mask_aligned", False):
        return

    def _aligned_sdpa_forward(module, query, key, value, attention_mask, *args, **kwargs):
        if (attention_mask is not None and isinstance(attention_mask, torch.Tensor)
                and attention_mask.is_cuda and attention_mask.ndim >= 2
                and torch.is_grad_enabled()):
            kv = attention_mask.shape[-1]
            unaligned_stride = (attention_mask.stride(-1) != 1 or attention_mask.stride(-2) % 8 != 0)
            unaligned_bool = (attention_mask.dtype == torch.bool and kv % 8 != 0)
            if unaligned_stride or unaligned_bool:
                aligned = ((kv + 7) // 8) * 8
                if attention_mask.dtype == torch.bool:
                    buf = torch.empty((*attention_mask.shape[:-1], aligned), dtype=query.dtype, device=attention_mask.device)
                    view = buf[..., :kv]
                    view.fill_(torch.finfo(query.dtype).min)
                    view.masked_fill_(attention_mask, 0.0)
                else:
                    buf = torch.empty((*attention_mask.shape[:-1], aligned), dtype=attention_mask.dtype, device=attention_mask.device)
                    view = buf[..., :kv]
                    view.copy_(attention_mask)
                attention_mask = view
        return orig(module, query, key, value, attention_mask, *args, **kwargs)

    _aligned_sdpa_forward._agenti_mask_aligned = True
    ALL_ATTENTION_FUNCTIONS.register("sdpa", _aligned_sdpa_forward)
    sdpa_attention.sdpa_attention_forward = _aligned_sdpa_forward


def load_continuous_backbone(args):
    """Load supported native models from the configured existing HF cache."""
    import transformers
    _ensure_c_compiler()
    _ensure_triton_autotuner_threadsafe()
    _ensure_sdpa_mask_aligned()
    if args.model_id not in CONTINUOUS_MODELS:
        raise ValueError("The new communication method requires one of the five documented backbones.")
    factory = getattr(transformers, "AutoModelForMultimodalLM", None)
    if factory is None:
        raise RuntimeError("Installed Transformers lacks AutoModelForMultimodalLM. Inspect the existing "
                           "environment before upgrading; MedGemma 2 documents Transformers >=5.10.1.")
    dtype = getattr(args, "dtype", "auto")
    if dtype != "auto":
        dtype = getattr(torch, dtype, None)
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("dtype must be auto, float16, bfloat16 or float32.")
    options = {"revision": getattr(args, "model_revision", None), "local_files_only": True,
               "trust_remote_code": False,
               "token": os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")}
    if getattr(args, "hf_cache", None):
        options["cache_dir"] = _continuous_cache_dir(args.hf_cache, args.model_id)
    weights_path = getattr(args, "native_weights_path", None)
    processor_path = weights_path if weights_path and getattr(args, "native_processor_from_weights", False) else (getattr(args, "processor_id", None) or args.model_id)
    processor = AutoProcessor.from_pretrained(processor_path, **options)
    kwargs = {**options, "dtype": dtype, "device_map": getattr(args, "device_map", "auto")}
    frozen_offload = bool(getattr(args, "native_frozen_cpu_offload", False))
    if frozen_offload:
        kwargs["device_map"] = "cpu"
    native_max_memory = getattr(args, "native_max_memory", None)
    memory_budget = getattr(args, "max_memory_per_gpu", None)
    if native_max_memory is not None and not frozen_offload:
        if not torch.cuda.is_available():
            raise ValueError("native_max_memory requires CUDA.")
        kwargs["max_memory"] = dict(native_max_memory)
    elif memory_budget is not None and not frozen_offload:
        import re
        if not re.fullmatch(r"[1-9][0-9]*(?:MiB|GiB)", memory_budget) or not torch.cuda.is_available():
            raise ValueError("max_memory_per_gpu requires CUDA and an explicit MiB or GiB budget.")
        kwargs["max_memory"] = {index: memory_budget for index in range(torch.cuda.device_count())}
    if getattr(args, "load_in_4bit", False):
        from transformers import BitsAndBytesConfig
        compute = dtype if dtype != "auto" else (
            torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32)
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type=getattr(args, "quantization_type", "nf4"),
            bnb_4bit_use_double_quant=getattr(args, "double_quant", True), bnb_4bit_compute_dtype=compute)
    model = factory.from_pretrained(weights_path or args.model_id, **kwargs)
    if torch.cuda.is_available() and not frozen_offload:
        for _index in range(torch.cuda.device_count()):
            torch.cuda.synchronize(_index)
    if args.mode == "train" and not frozen_offload and any(str(device) in {"cpu", "disk"} for device in getattr(model, "hf_device_map", {}).values()):
        raise RuntimeError("Differentiable training requires all backbone weights on the requested GPUs; CPU/disk weight offload was not enabled.")
    expected = CONTINUOUS_MODELS[args.model_id]
    if getattr(model.config, "model_type", None) != expected:
        raise RuntimeError(f"Expected native {expected} implementation for {args.model_id}.")
    model.eval().requires_grad_(False)
    model.model_id = args.model_id
    model._native_continuous_api = True
    if frozen_offload:
        from tools import FrozenWeightOffload
        FrozenWeightOffload(model, "cuda:0")
    # The same API validation runs for direct text and continuous comparisons.
    ContinuousBackbone(model, processor, args)
    return model, processor


def _continuous_splice(ids, spans, placeholder):
    """Replace nonoverlapping marker spans and retain an auxiliary-field index map."""
    result, source, locations, cursor = [], [], {}, 0
    for start, stop, name, count in sorted(spans):
        if start < cursor or stop <= start or start < 0 or stop > len(ids) or count < 1:
            raise ValueError("Invalid or overlapping continuous marker spans.")
        result.extend(ids[cursor:start]); source.extend(range(cursor, start))
        locations[name] = list(range(len(result), len(result) + count))
        result.extend([placeholder] * count); source.extend([-1] * count)
        cursor = stop
    result.extend(ids[cursor:]); source.extend(range(cursor, len(ids)))
    return result, source, locations


class ContinuousBackbone:
    """Native image handling with differentiable continuous-position injection.

    slots_batch[row] maps a unique text marker to an [n, width] tensor. Markers
    must tokenize as exact spans. Every supplied slot is injected and returned;
    callers distinguish outgoing queries from incoming messages by marker name.
    """
    protocol = "native_multimodal_continuous_v1"

    def __init__(self, model, processor, args=None):
        import inspect
        self.model, self.processor = model, processor
        self.tokenizer = processor.tokenizer
        self.embedding, self.head = model.get_input_embeddings(), model.get_output_embeddings()
        self.core = getattr(model, "model", None)
        if self.core is None or self.head is None:
            raise RuntimeError("Native multimodal model must expose .model and its output head.")
        self.device, self.dtype = self.embedding.weight.device, self.embedding.weight.dtype
        self.device = getattr(model, "_offload_execution_device", self.device)
        if self.device.type == "meta":
            raise RuntimeError("Continuous injection requires the input embedding on an execution device.")
        self.width = self.embedding.weight.shape[1]
        self.text_config = getattr(model.config, "text_config", model.config)
        self.family = getattr(model.config, "model_type", None)
        if self.family not in {"qwen3_5", "gemma4"}:
            raise RuntimeError("ContinuousBackbone only supports native Qwen3.5 and Gemma4 models.")
        self.context_limit = getattr(self.text_config, "max_position_embeddings", None)
        self.checkpointing = bool(getattr(args, "gradient_checkpointing", False))
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            raise RuntimeError("The native tokenizer must supply its own padding token.")
        self.yes_id, self.no_id = [self._answer_id(word) for word in ("Yes", "No")]
        processor.yes_token_id, processor.no_token_id = self.yes_id, self.no_id
        self.placeholder = self._placeholder_id()
        self.language = getattr(self.core, "language_model", None)
        self.has_ple = bool(getattr(self.text_config, "hidden_size_per_layer_input", 0))
        if self.has_ple:
            method = getattr(self.language, "get_per_layer_inputs", None)
            if not callable(method) or "input_ids" not in inspect.signature(method).parameters:
                raise RuntimeError("Installed Gemma4 lacks the public token-identity PLE API required "
                                   "to omit only continuous-position token IDs.")
            if not callable(getattr(self.language, "project_per_layer_inputs", None)):
                raise RuntimeError("Installed Gemma4 lacks its separate context projection PLE API.")

    def _answer_id(self, word):
        """Require the agreed answer to be one ordinary vocabulary token."""
        ids = self.tokenizer.encode(word, add_special_tokens=False)
        if len(ids) != 1 or ids[0] in self.tokenizer.all_special_ids:
            raise RuntimeError(f"Native Yes/No scoring requires a single ordinary token for {word!r}.")
        return ids[0]

    def _placeholder_id(self):
        """Choose bookkeeping text whose embedding and PLE will both be replaced."""
        for text in ("x", ".", "the", "0"):
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in self.tokenizer.all_special_ids and ids[0] < len(self.embedding.weight):
                return ids[0]
        raise RuntimeError("Tokenizer has no supported ordinary bookkeeping token.")

    def embed_tokens(self, ids):
        """Use the native embedding forward, including Gemma's embedding scale."""
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        return self.embedding(ids).detach()

    def provenance(self):
        """Record the loaded implementation and the precise continuous-position rule."""
        import transformers
        return {"protocol": self.protocol, "model_id": getattr(self.model, "model_id", None),
                "resolved_revision": getattr(self.model.config, "_commit_hash", None),
                "transformers_version": transformers.__version__, "width": self.width,
                "dtype": str(self.dtype), "model_type": self.family,
                "continuous_ple": "zero_token_identity_keep_native_context_projection" if self.has_ple else "not_present",
                "native_chat_template": True, "enable_thinking": False,
                "frozen_weight_cpu_streaming": hasattr(self.model, "_frozen_weight_offloader")}

    def check_length(self, length):
        """Reject oversize input instead of truncating any patient evidence."""
        if self.context_limit and length > self.context_limit:
            raise RuntimeError(f"Input requires {length} positions; backbone limit is {self.context_limit}. "
                               "No truncation was applied.")

    def prepare(self, messages_batch, check_length=True):
        """Batch the native processor once so image ownership remains native."""
        if not messages_batch:
            raise ValueError("A nonempty patient batch is required.")
        image_counts = []
        for conversation in messages_batch:
            images = 0
            for message in conversation:
                content = message.get("content", [])
                for part in content if isinstance(content, list) else []:
                    if part.get("type") in {"video", "audio"}:
                        raise ValueError("Clinical comparisons currently accept text and still images only.")
                    images += int(part.get("type") == "image")
            image_counts.append(images)
        inputs = dict(self.processor.apply_chat_template(messages_batch, tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=True,
            return_tensors="pt", padding=True, truncation=False))
        if "input_ids" not in inputs or "attention_mask" not in inputs:
            raise RuntimeError("Native processor did not return token IDs and attention masks.")
        ids, masks = inputs["input_ids"], inputs["attention_mask"]
        if ids.ndim != 2 or masks.shape != ids.shape or ids.shape[0] != len(messages_batch):
            raise RuntimeError("Native processor returned inconsistent patient batch dimensions.")
        if not bool((masks[:, -1] == 1).all()) or bool((masks[:, :-1] > masks[:, 1:]).any()):
            raise RuntimeError("Native prompts must be left padded with a final active answer position.")
        image_id = getattr(self.model.config, "image_token_id", None)
        if image_id is None:
            image_id = getattr(self.model.config, "image_token_index", None)
        if image_id is not None:
            for row, expected in enumerate(image_counts):
                actual = int(((ids[row] == image_id) & masks[row].bool()).sum())
                if bool(expected) != bool(actual):
                    raise RuntimeError("Native image placeholders do not match the patient's image ownership.")
        if check_length:
            self.check_length(ids.shape[1])
        return {key: value.to(device=self.device) if isinstance(value, torch.Tensor) else value
                for key, value in inputs.items()}, image_counts

    def _prepare_slots(self, inputs, slots_batch):
        """Splice marker spans and every token-aligned processor field together."""
        ids, masks = inputs["input_ids"], inputs["attention_mask"]
        if len(slots_batch) != len(ids):
            raise ValueError("Supply one slot dictionary per patient.")
        rows, maps, locations = [], [], []
        for row, slots in enumerate(slots_batch):
            active = ids[row][masks[row].bool()].tolist()
            spans = []
            for marker, value in slots.items():
                if not isinstance(marker, str) or not marker:
                    raise ValueError("Continuous markers must be nonempty strings.")
                if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[1] != self.width or len(value) < 1:
                    raise ValueError("Every continuous value must be a nonempty [positions, hidden_width] tensor.")
                if not bool(torch.isfinite(value).all()):
                    raise ValueError("Continuous input contains NaN or infinity.")
                needle = self.tokenizer.encode(marker, add_special_tokens=False)
                if not needle or any(token in self.tokenizer.all_special_ids for token in needle):
                    raise ValueError("Continuous markers must tokenize as ordinary text.")
                starts = [start for start in range(len(active) - len(needle) + 1)
                          if active[start:start + len(needle)] == needle]
                if len(starts) != 1:
                    raise ValueError(f"Continuous marker {marker!r} must occur as exactly one token span; "
                                     "place whitespace around markers and avoid their text in patient data.")
                spans.append((starts[0], starts[0] + len(needle), marker, len(value)))
            new_ids, source, positions = _continuous_splice(active, spans, self.placeholder)
            rows.append(new_ids); maps.append(source); locations.append(positions)
        length = max(map(len, rows))
        self.check_length(length)
        result = {}
        for key, value in inputs.items():
            if key == "position_ids":
                continue  # Native positions must be recomputed after changing sequence lengths.
            if isinstance(value, torch.Tensor) and value.ndim == 2 and value.shape == ids.shape:
                field = []
                for row, source in enumerate(maps):
                    old = value[row][masks[row].bool()].tolist()
                    new = rows[row] if key == "input_ids" else (
                        [1] * len(source) if key == "attention_mask" else [old[i] if i >= 0 else 0 for i in source])
                    pad = self.tokenizer.pad_token_id if key == "input_ids" else 0
                    field.append([pad] * (length - len(new)) + new)
                result[key] = torch.tensor(field, device=value.device, dtype=value.dtype)
            else:
                result[key] = value
        for row, positions in enumerate(locations):
            left = length - len(rows[row])
            locations[row] = {name: [p + left for p in where] for name, where in positions.items()}
        if self.family == "gemma4":
            result["position_ids"] = (result["attention_mask"].cumsum(-1) - 1).clamp_min(0)
        return result, locations

    def _run(self, inputs, locations, slots_batch, return_features=False, use_cache=False, past_key_values=None, skip_head=False):
        """Keep hooks active for each forward, including checkpoint recomputation."""
        from types import MethodType
        if getattr(self.model, "_continuous_injection_active", False):
            raise RuntimeError("Concurrent continuous forwards on the same model are unsupported.")
        self.model._continuous_injection_active = True
        mask = torch.zeros_like(inputs["input_ids"], dtype=torch.bool)
        for row, positions in enumerate(locations):
            for where in positions.values():
                mask[row, where] = True
        called = []
        def inject(module, arguments, output):
            if output.ndim != 3 or output.shape[:2] != mask.shape or called:
                raise RuntimeError("Native input embedding hook did not receive one complete patient batch.")
            called.append(True)
            result = output.clone()
            for row, positions in enumerate(locations):
                for name, where in positions.items():
                    result[row, where] = slots_batch[row][name].to(result)
            return result
        hook = None
        original, had_override, ple_calls = None, False, []
        layer_overrides = []
        try:
            hook = self.embedding.register_forward_hook(inject)
            if self.checkpointing and torch.is_grad_enabled() and not use_cache and not hasattr(self.model, "_frozen_weight_offloader"):
                from functools import partial
                from torch.utils.checkpoint import checkpoint as _layer_checkpoint
                from transformers.modeling_layers import GradientCheckpointingLayer
                def _make_ckpt(mod, fn):
                    def _ckpt_forward(*a, **kw):
                        needs = (any(torch.is_tensor(x) and x.requires_grad for x in a)
                                 or any(torch.is_tensor(v) and v.requires_grad for v in kw.values())
                                 or any(p.requires_grad for p in mod.parameters()))
                        if torch.is_grad_enabled() and needs:
                            return _layer_checkpoint(partial(fn, **kw), *a, use_reentrant=False)
                        return fn(*a, **kw)
                    return _ckpt_forward
                for module in self.core.modules():
                    if isinstance(module, GradientCheckpointingLayer):
                        had = "forward" in module.__dict__
                        prev = module.__dict__.get("forward")
                        orig_fn = module.forward
                        module.forward = _make_ckpt(module, orig_fn)
                        layer_overrides.append((module, had, prev))
            if self.has_ple:
                original = self.language.get_per_layer_inputs
                had_override = "get_per_layer_inputs" in self.language.__dict__
                def token_ple(owner, input_ids, inputs_embeds=None):
                    if input_ids is None:
                        raise RuntimeError("Reverse token lookup is prohibited for continuous inputs. "
                                           "Installed Gemma4 must retain real token IDs for its PLE lookup.")
                    values = original(input_ids, inputs_embeds)
                    if values.ndim != 4 or values.shape[:2] != mask.shape:
                        raise RuntimeError("Unexpected native per-layer token embedding shape.")
                    ple_calls.append(True)
                    return values.masked_fill(mask.to(values.device)[..., None, None], 0)
                self.language.get_per_layer_inputs = MethodType(token_ple, self.language)
            native_options = {"use_cache": use_cache, "return_dict": True}
            if past_key_values is not None:
                native_options["past_key_values"] = past_key_values
            if self.family == "gemma4":
                native_options["logits_to_keep"] = 0  # Retain states needed for every query position.
            outputs = self.core(**inputs, **native_options)
            hidden = getattr(outputs, "last_hidden_state", None)
            if not called or hidden is None or hidden.shape[:2] != mask.shape:
                raise RuntimeError("Native model must return every sequence position without tail slicing.")
            if self.has_ple and not ple_calls:
                raise RuntimeError("Installed Gemma4 bypassed its public token PLE API; continuous rule not applied.")
            # Left padding guarantees that the final state precedes the answer token.
            head_dtype = self.head.weight.dtype if self.head.weight.is_floating_point() else hidden.dtype
            head_device = self.device if hasattr(self.model, "_frozen_weight_offloader") else self.head.weight.device
            logits = None if skip_head else self.head(hidden[:, -1].to(device=head_device, dtype=head_dtype))
            cap = getattr(self.text_config, "final_logit_softcapping", None)
            if cap is not None and logits is not None:
                if cap <= 0:
                    raise RuntimeError("Invalid native final logit softcapping value.")
                logits = torch.tanh(logits / cap) * cap
            selected = [hidden[row, where].to(self.device) for row, positions in enumerate(locations)
                        for where in positions.values()]
            if return_features:
                return {"answer_logits": logits.float() if logits is not None else None, "hidden": hidden,
                        "cache": getattr(outputs, "past_key_values", None),
                        "query_states": [dict(zip(row, selected[sum(len(p) for p in locations[:i]):sum(len(p) for p in locations[:i+1])]))
                                         for i, row in enumerate(locations)]}
            return (logits.float(), *selected)
        finally:
            for module, had, prev in layer_overrides:
                if had:
                    module.forward = prev
                else:
                    delattr(module, "forward")
            if hook is not None:
                hook.remove()
            if original is not None:
                if had_override:
                    self.language.get_per_layer_inputs = original
                else:
                    delattr(self.language, "get_per_layer_inputs")
            self.model._continuous_injection_active = False

    def forward(self, messages_batch, slots_batch):
        """Return outgoing states and full vocabulary answer logits without decoding."""
        if len(messages_batch) != len(slots_batch):
            raise ValueError("Supply one slot dictionary per patient.")
        for conversation, slots in zip(messages_batch, slots_batch):
            text = []
            for message in conversation:
                content = message.get("content", "")
                text.extend([content] if isinstance(content, str) else
                            [part.get("text", "") for part in content if part.get("type") == "text"])
            for marker in slots:
                if not isinstance(marker, str) or not marker or sum(part.count(marker) for part in text) != 1:
                    raise ValueError("Every continuous marker must occur exactly once in the patient's chat text.")
        inputs, images = self.prepare(messages_batch, check_length=False)
        inputs, locations = self._prepare_slots(inputs, slots_batch)
        outputs = self._run(inputs, locations, slots_batch)
        logits, selected = outputs[0], iter(outputs[1:])
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Native answer logits contain NaN or infinity.")
        states = [{name: next(selected) for name in row} for row in locations]
        if any(not bool(torch.isfinite(value).all()) for row in states for value in row.values()):
            raise RuntimeError("Native continuous states contain NaN or infinity.")
        counts = [{"input_tokens": int(inputs["attention_mask"][row].sum()),
                   "continuous_positions": sum(map(len, positions.values())),
                   "latent_input_tokens": sum(map(len, positions.values())),
                   "input_images": images[row], "generated_text_tokens": 0}
                  for row, positions in enumerate(locations)]
        return {"query_states": states, "answer_logits": logits, "counts": counts}


def _record_native_generation_usage(model, bridge, inputs, images, outputs):
    """Count native generated positions up to the first stop token per patient."""
    generated = outputs[:, inputs["input_ids"].shape[1]:].detach().cpu().tolist()
    eos = getattr(model.generation_config, "eos_token_id", None)
    stops = set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}
    special = set(bridge.tokenizer.all_special_ids)
    usage = []
    for row, tokens in enumerate(generated):
        stop = next((i + 1 for i, token in enumerate(tokens) if token in stops), len(tokens))
        active = tokens[:stop]
        usage.append({"input_positions": int(inputs["attention_mask"][row].sum()),
                      "generated_positions": len(active),
                      "generated_text_tokens": sum(token not in special for token in active),
                      "latent_positions": 0, "input_images": images[row]})
    model._last_native_usage = usage
