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

    
def load_backbone(args):
    """Entry point used by main.py."""
    card = getattr(args, "resolved_system_card", {})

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
        from data_utils import evidence_pieces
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
