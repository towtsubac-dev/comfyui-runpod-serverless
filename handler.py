import base64
import os
import time
import uuid
import json
import subprocess
import hashlib
import re
from urllib.parse import urlparse

import requests
import runpod
from lora_url_policy import lora_source, open_signed_lora
from memory_diagnostics import monitor_generation_memory


# ============================================================
# ComfyUI
# ============================================================

COMFYUI_URL = "http://127.0.0.1:8188"
COMFYUI_DIR = "/workspace/ComfyUI"


# ============================================================
# MiniMax H3 models
# ============================================================

H3_MODEL_FILES = {
    "diffusion_model":
        "/workspace/ComfyUI/models/diffusion_models/"
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors",

    "text_encoder":
        "/workspace/ComfyUI/models/text_encoders/"
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",

    "video_vae":
        "/workspace/ComfyUI/models/vae/"
        "minimax_h3_video_vae_int8_convrot.safetensors",

    "audio_vae":
        "/workspace/ComfyUI/models/vae/"
        "minimax_h3_audio_vae_fp32.safetensors",

    "turbo_lora":
        "/workspace/ComfyUI/models/loras/"
        "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",



}

H3_MODEL_NAMES = {
    "diffusion_model":
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "text_encoder":
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "video_vae":
        "minimax_h3_video_vae_int8_convrot.safetensors",
    "audio_vae":
        "minimax_h3_audio_vae_fp32.safetensors",
    "turbo_lora":
        "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",



}


def download_registered_lora(item):
    registered = item.get("registered")
    if not isinstance(registered, dict):
        raise ValueError("Missing registered LoRA metadata.")
    lora_id = registered.get("id")
    digest = registered.get("sha256")
    size = registered.get("size")
    url = registered.get("url")
    if not isinstance(lora_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", lora_id):
        raise ValueError("Invalid registered LoRA ID.")
    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Invalid registered LoRA SHA256.")
    if type(size) is not int or not 16 <= size <= 2 * 1024 ** 3:
        raise ValueError("Invalid registered LoRA size.")
    provider = lora_source(url, lora_id)

    directory = os.path.join(COMFYUI_DIR, "models", "loras")
    os.makedirs(directory, exist_ok=True)
    filename = "library_" + lora_id + "_" + digest[:16] + ".safetensors"
    target = os.path.join(directory, filename)
    if os.path.isfile(target) and os.path.getsize(target) == size:
        with open(target, "rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() == digest:
                return filename
    temporary = target + "." + uuid.uuid4().hex + ".tmp"
    try:
        hasher = hashlib.sha256()
        total = 0
        with open_signed_lora(url, provider, timeout=(15, 180)) as response:
            with open(temporary, "wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > size:
                        raise ValueError("Registered LoRA exceeds declared size.")
                    hasher.update(chunk)
                    output.write(chunk)
        if total != size or hasher.hexdigest() != digest:
            raise ValueError("Registered LoRA checksum or size mismatch.")
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return filename


def resolve_optional_loras(job_input, prompt):
    requested = job_input.get("loras")
    if requested is None:
        requested = []

    if not isinstance(requested, list) or len(requested) > 5:
        raise ValueError("input.loras must be a list of at most 5 LoRAs.")

    selected = []
    seen = set()
    added_triggers = []

    for item in requested:
        if not isinstance(item, dict):
            raise ValueError("Each input.loras item must be an object.")

        selection = str(item.get("name", "")).strip().lower()
        is_library = selection.startswith("library:") and re.fullmatch(r"library:[a-z0-9][a-z0-9_-]{0,63}", selection)
        if is_library:
            raw_strength = item.get("strength", 1.0)
            try:
                strength = float(raw_strength)
            except (TypeError, ValueError):
                raise ValueError("Invalid registered LoRA strength.")
            if not -1.5 <= strength <= 1.5:
                raise ValueError("Registered LoRA strength must be between -1.5 and 1.5.")
            if selection in seen:
                raise ValueError("Duplicate optional LoRA selection.")
            seen.add(selection)
            registered = item.get("registered")
            if not isinstance(registered, dict) or registered.get("id") != selection[8:]:
                raise ValueError("Registered LoRA ID mismatch.")
            filename = download_registered_lora(item)
            selected.append({"key": selection, "lora_name": filename, "strength": strength, "trigger": ""})
            continue
        raise ValueError(f"Unsupported optional LoRA selection: {selection}")

    return prompt, selected, added_triggers


def log_lora_selection(mode, optional_loras, added_triggers):
    print(f"[H3] mode={mode}", flush=True)
    print(f"[LoRA] turbo=1.0", flush=True)

    if not optional_loras:
        print("[LoRA] optional=none", flush=True)
        return

    for item in optional_loras:
        print(
            f"[LoRA] optional={item['key']} strength={item['strength']:.2f}",
            flush=True,
        )

    for item in added_triggers:
        print(
            f"[LoRA] trigger={item['trigger']} added={str(item['added']).lower()}",
            flush=True,
        )


# ============================================================
# First test settings
# ============================================================

DEFAULT_WIDTH = 864
DEFAULT_HEIGHT = 480
DEFAULT_LENGTH = 124
DEFAULT_STEPS = 8
DEFAULT_SHIFT_VIDEO = 12.0
DEFAULT_SHIFT_AUDIO = 3.0
DEFAULT_LORA_STRENGTH = 1.0
DEFAULT_TIMEOUT = 900


# ============================================================
# Start / wait for ComfyUI
# ============================================================

_comfy_process = None


def start_comfyui():
    global _comfy_process

    print("Starting ComfyUI...", flush=True)

    _comfy_process = subprocess.Popen(
        [
            "python",
            "main.py",
            "--listen",
            "127.0.0.1",
            "--port",
            "8188",
            "--use-sage-attention",
            "--fast-disk",
        ],
        cwd=COMFYUI_DIR,
        stdout=None,
        stderr=None,
    )

    return _comfy_process


def wait_for_comfyui(timeout=180):
    print("Waiting for ComfyUI...", flush=True)

    start = time.time()

    while time.time() - start < timeout:
        if _comfy_process is not None and _comfy_process.poll() is not None:
            raise RuntimeError(
                f"ComfyUI exited during startup with code "
                f"{_comfy_process.returncode}"
            )

        try:
            response = requests.get(
                f"{COMFYUI_URL}/system_stats",
                timeout=5,
            )

            if response.status_code == 200:
                print("ComfyUI is ready.", flush=True)
                return True

        except Exception:
            pass

        time.sleep(2)

    raise RuntimeError("ComfyUI did not become ready in time.")


def ensure_comfyui():
    global _comfy_process

    if _comfy_process is None:
        start_comfyui()

    try:
        response = requests.get(
            f"{COMFYUI_URL}/system_stats",
            timeout=5,
        )
        if response.status_code == 200:
            return True
    except Exception:
        pass

    return wait_for_comfyui()


# ============================================================
# HTTP helpers
# ============================================================

def comfy_get(path, params=None):
    response = requests.get(
        f"{COMFYUI_URL}{path}",
        params=params,
        timeout=30,
    )
    response.raise_for_status()
    return response


def comfy_post(path, payload, timeout=60):
    response = requests.post(
        f"{COMFYUI_URL}{path}",
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()
    return response


# ============================================================
# Upload image
# ============================================================

def upload_image(image_bytes, filename="input.png"):
    response = requests.post(
        f"{COMFYUI_URL}/upload/image",
        files={
            "image": (
                filename,
                image_bytes,
                "application/octet-stream",
            )
        },
        data={
            "overwrite": "true",
        },
        timeout=60,
    )

    response.raise_for_status()

    data = response.json()
    print("Uploaded image:", data, flush=True)

    return data["name"]


# ============================================================
# Queue / result helpers
# ============================================================

def queue_prompt(workflow):
    client_id = str(uuid.uuid4())

    response = comfy_post(
        "/prompt",
        {
            "prompt": workflow,
            "client_id": client_id,
        },
        timeout=60,
    )

    data = response.json()

    if data.get("node_errors"):
        raise RuntimeError(
            f"ComfyUI node validation failed: {data['node_errors']}"
        )

    prompt_id = data.get("prompt_id")

    if not prompt_id:
        raise RuntimeError(
            f"No prompt_id returned: {data}"
        )

    print(
        f"Queued ComfyUI prompt: {prompt_id}",
        flush=True,
    )

    return prompt_id


def wait_for_result(prompt_id, timeout=DEFAULT_TIMEOUT):
    print(
        f"Waiting for ComfyUI prompt: {prompt_id}",
        flush=True,
    )

    start = time.time()

    while time.time() - start < timeout:
        response = comfy_get(
            f"/history/{prompt_id}"
        )

        history = response.json()

        if prompt_id in history:
            record = history[prompt_id]

            status = record.get("status", {})
            status_str = status.get(
                "status_str",
                "",
            )

            print(
                "ComfyUI status:",
                status_str,
                flush=True,
            )

            if status_str == "success":
                return record

            if status_str in (
                "error",
                "failed",
                "canceled",
            ):
                raise RuntimeError(
                    f"ComfyUI job failed: {record}"
                )

        time.sleep(2)

    raise TimeoutError(
        f"ComfyUI job timed out after {timeout} seconds."
    )


# ============================================================
# Download output
# ============================================================

def download_output(
    filename,
    subfolder="",
    file_type="output",
):
    response = comfy_get(
        "/view",
        params={
            "filename": filename,
            "subfolder": subfolder,
            "type": file_type,
        },
    )

    return response.content


def extract_outputs(record):
    outputs = record.get("outputs", {})
    result = []

    for node_id, node_output in outputs.items():
        if not isinstance(node_output, dict):
            continue
        for key, items in node_output.items():
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                filename = item.get("filename")
                if not isinstance(filename, str) or not filename:
                    continue
                result.append({
                    "type": key,
                    "filename": filename,
                    "subfolder": item.get("subfolder", ""),
                    "file_type": item.get("type", "output"),
                    "node_id": node_id,
                })

    return result


# ============================================================
# Build H3 I2V workflow
# ============================================================

def build_h3_i2v_workflow(
    image_filename,
    prompt,
    width=DEFAULT_WIDTH,
    height=DEFAULT_HEIGHT,
    length=DEFAULT_LENGTH,
    steps=DEFAULT_STEPS,
    seed=None,
    optional_loras=None,
):
    if seed is None:
        seed = (
            int.from_bytes(
                os.urandom(8),
                "big",
            )
            % 10_000_000_000
        )

    workflow = {
        "1": {
            "class_type": "LoadImage",
            "inputs": {
                "image": image_filename,
            },
        },

        "2": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name":
                    H3_MODEL_NAMES[
                        "diffusion_model"
                    ],
                "weight_dtype": "default",
            },
        },

        "3": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name":
                    H3_MODEL_NAMES[
                        "text_encoder"
                    ],
                "type": "minimax",
                "device": "default",
            },
        },

        "4": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name":
                    H3_MODEL_NAMES[
                        "video_vae"
                    ],
            },
        },

        "5": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name":
                    H3_MODEL_NAMES[
                        "audio_vae"
                    ],
            },
        },

        "6": {
            "class_type":
                "MiniMaxH3ImageToVideo",
            "inputs": {
                "clip": ["3", 0],
                "vae": ["4", 0],
                "first_frame": ["1", 0],
                "prompt": prompt,
                "width": width,
                "height": height,
                "length": length,
            },
        },

        "7": {
            "class_type":
                "EmptyMiniMaxH3LatentAV",
            "inputs": {
                "width": width,
                "height": height,
                "length": length,
            },
        },

        "8": {
            "class_type":
                "MiniMaxH3SigmaShift",
            "inputs": {
                "model": ["2", 0],
                "shift_video":
                    DEFAULT_SHIFT_VIDEO,
                "shift_audio":
                    DEFAULT_SHIFT_AUDIO,
            },
        },

        "9": {
            "class_type":
                "LoraLoaderModelOnly",
            "inputs": {
                "model": ["8", 0],
                "lora_name":
                    H3_MODEL_NAMES[
                        "turbo_lora"
                    ],
                "strength_model":
                    DEFAULT_LORA_STRENGTH,
            },
        },

        "10": {
            "class_type":
                "KSamplerSelect",
            "inputs": {
                "sampler_name":
                    "res_multistep",
            },
        },

        "11": {
            "class_type":
                "BasicScheduler",
            "inputs": {
                "model": ["9", 0],
                "scheduler": "simple",
                "steps": steps,
                "denoise": 1.0,
            },
        },

        "12": {
            "class_type":
                "BasicGuider",
            "inputs": {
                "model": ["9", 0],
                "conditioning": ["6", 0],
            },
        },

        "13": {
            "class_type": "RandomNoise",
            "inputs": {
                "noise_seed": seed,
            },
        },

        "14": {
            "class_type":
                "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["13", 0],
                "guider": ["12", 0],
                "sampler": ["10", 0],
                "sigmas": ["11", 0],
                "latent_image": ["7", 0],
            },
        },

        "15": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["14", 0],
                "vae": ["4", 0],
            },
        },

        "16": {
            "class_type":
                "VAEDecodeAudio",
            "inputs": {
                "samples": ["14", 0],
                "vae": ["5", 0],
            },
        },

        "17": {
            "class_type": "CreateVideo",
            "inputs": {
                "images": ["15", 0],
                "audio": ["16", 0],
                "fps": 24,
                "bit_depth": 8,
            },
        },

        "18": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["17", 0],
                "filename_prefix":
                    "video/MiniMax_H3",
                "format": "mp4",
                "codec": "h264",
            },
        },
    }

    if optional_loras:
        previous_model_node = "9"
        for index, lora in enumerate(optional_loras, start=19):
            node_id = str(index)
            workflow[node_id] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": [previous_model_node, 0],
                    "lora_name": lora["lora_name"],
                    "strength_model": lora["strength"],
                },
            }
            previous_model_node = node_id

        workflow["11"]["inputs"]["model"] = [previous_model_node, 0]
        workflow["12"]["inputs"]["model"] = [previous_model_node, 0]

    return workflow


# ============================================================
# Build H3 T2V workflow
# ============================================================

def build_h3_t2v_workflow(prompt, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, length=DEFAULT_LENGTH, steps=DEFAULT_STEPS, seed=None, optional_loras=None):
    if seed is None:
        seed = int.from_bytes(os.urandom(8), "big") % 10_000_000_000

    workflow = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": H3_MODEL_NAMES["diffusion_model"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": H3_MODEL_NAMES["text_encoder"], "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": H3_MODEL_NAMES["video_vae"]}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": H3_MODEL_NAMES["audio_vae"]}},
        "5": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt, "width": width, "height": height, "length": length}},
        "6": {"class_type": "EmptyMiniMaxH3LatentAV", "inputs": {"width": width, "height": height, "length": length}},
        "7": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["1", 0], "shift_video": DEFAULT_SHIFT_VIDEO, "shift_audio": DEFAULT_SHIFT_AUDIO}},
        "8": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["7", 0], "lora_name": H3_MODEL_NAMES["turbo_lora"], "strength_model": DEFAULT_LORA_STRENGTH}},
        "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "10": {"class_type": "BasicScheduler", "inputs": {"model": ["8", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
        "11": {"class_type": "BasicGuider", "inputs": {"model": ["8", 0], "conditioning": ["5", 0]}},
        "12": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "13": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["12", 0], "guider": ["11", 0], "sampler": ["9", 0], "sigmas": ["10", 0], "latent_image": ["6", 0]}},
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["3", 0]}},
        "15": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["13", 0], "vae": ["4", 0]}},
        "16": {"class_type": "CreateVideo", "inputs": {"images": ["14", 0], "audio": ["15", 0], "fps": 24, "bit_depth": 8}},
        "17": {"class_type": "SaveVideo", "inputs": {"video": ["16", 0], "filename_prefix": "video/MiniMax_H3_T2V", "format": "mp4", "codec": "h264"}},
    }

    if optional_loras:
        previous_model_node = "8"
        for index, lora in enumerate(optional_loras, start=18):
            node_id = str(index)
            workflow[node_id] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": [previous_model_node, 0],
                    "lora_name": lora["lora_name"],
                    "strength_model": lora["strength"],
                },
            }
            previous_model_node = node_id

        workflow["10"]["inputs"]["model"] = [previous_model_node, 0]
        workflow["11"]["inputs"]["model"] = [previous_model_node, 0]

    return workflow


# ============================================================
# Health
# ============================================================

def health_check():
    response = comfy_get("/system_stats")
    stats = response.json()

    return {
        "status": "ok",
        "message": "ComfyUI is running",
        "h3_extend_revision": "v11-gradual-fade-preview",
        "system_stats": stats,
    }


# ============================================================
# H3 check
# ============================================================

def h3_check():
    models = {}
    all_models_ok = True

    for name, path in H3_MODEL_FILES.items():
        exists = os.path.isfile(path)

        size_bytes = (
            os.path.getsize(path)
            if exists
            else 0
        )

        models[name] = {
            "exists": exists,
            "path": path,
            "size_bytes": size_bytes,
            "size_gb": round(
                size_bytes / (1024 ** 3),
                3,
            ),
        }

        if not exists:
            all_models_ok = False

    object_info_error = None
    
    h3_nodes = {}

    try:
        response = comfy_get("/object_info")
        object_info = response.json()

        for node_name, node_data in object_info.items():
            lower = node_name.lower()

            if (
                "minimaxh3" in lower
                or "minimax" in lower
                or lower ==
                "emptymanimaxh3latentav"
            ):
                h3_nodes[node_name] = {
                    "display_name":
                        node_data.get(
                            "display_name"
                        ),
                    "category":
                        node_data.get(
                            "category"
                        ),
                }

    except Exception as exc:
        object_info_error = str(exc)

    native_i2v_exists = (
        "MiniMaxH3ImageToVideo"
        in h3_nodes
    )

    return {
        "status": (
            "ok"
            if (
                all_models_ok
                and native_i2v_exists
            )
            else "error"
        ),
        "h3_ready":
            all_models_ok
            and native_i2v_exists,
        "models_ok": all_models_ok,
        "nodes_ok": native_i2v_exists,
        "models": models,
        "h3_nodes": h3_nodes,
        "object_info_error": object_info_error,
    }

# ============================================================
# H3 native I2V node schema
# ============================================================


# ============================================================
# H3 text-to-video generation
# ============================================================

def h3_t2v_generate(job_input):
    ensure_comfyui()
    prompt = job_input.get("prompt")
    if not prompt:
        raise ValueError("Missing input.prompt.")
    prompt, optional_loras, added_triggers = resolve_optional_loras(job_input, prompt)
    log_lora_selection("T2V", optional_loras, added_triggers)
    width = int(job_input.get("width", DEFAULT_WIDTH))
    height = int(job_input.get("height", DEFAULT_HEIGHT))
    length = int(job_input.get("length", DEFAULT_LENGTH))
    steps = int(job_input.get("steps", DEFAULT_STEPS))
    seed = job_input.get("seed")
    if seed is not None:
        seed = int(seed)
    workflow = build_h3_t2v_workflow(prompt=prompt, width=width, height=height, length=length, steps=steps, seed=seed, optional_loras=optional_loras)
    prompt_id = queue_prompt(workflow)
    history = wait_for_result(prompt_id)
    results = []
    for output in extract_outputs(history):
        content = download_output(output["filename"], output.get("subfolder", ""), output.get("file_type", "output"))
        results.append({"type": output["type"], "filename": output["filename"], "data": base64.b64encode(content).decode("utf-8")})
    return {"prompt_id": prompt_id, "outputs": results}


# ============================================================
# H3 image-to-video generation
# ============================================================

def h3_generate(job_input):
    from video_frame_r2 import download_frame, fit_frame

    ensure_comfyui()

    image_b64 = job_input.get("image")
    image_url = job_input.get("image_url")
    first_frame_url = job_input.get("first_frame_url")

    if not image_b64 and not image_url and not first_frame_url:
        raise ValueError(
            "Missing start image."
        )

    prompt = job_input.get(
        "prompt",
        (
            "Create a natural cinematic video "
            "from the input image. "
            "Preserve the subject identity and "
            "overall composition. "
            "Use smooth realistic motion and "
            "subtle camera movement. "
            "Audio: natural ambient sound "
            "appropriate to the scene."
        ),
    )

    prompt, optional_loras, added_triggers = resolve_optional_loras(job_input, prompt)
    log_lora_selection("I2V", optional_loras, added_triggers)

    width = int(
        job_input.get(
            "width",
            DEFAULT_WIDTH,
        )
    )

    height = int(
        job_input.get(
            "height",
            DEFAULT_HEIGHT,
        )
    )

    length = int(
        job_input.get(
            "length",
            DEFAULT_LENGTH,
        )
    )

    steps = int(
        job_input.get(
            "steps",
            DEFAULT_STEPS,
        )
    )

    seed = job_input.get("seed")

    if seed is not None:
        seed = int(seed)

    if first_frame_url is not None:
        image_bytes = fit_frame(
            download_frame(first_frame_url), width, height, job_input.get("first_frame_fit")
        )
    elif image_url:
        if not image_url.startswith(("https://", "http://")):
            raise ValueError(
                "input.image_url must start with http:// or https://"
            )

        try:
            response = requests.get(
                image_url,
                timeout=60,
                allow_redirects=True,
            )
            response.raise_for_status()
            image_bytes = response.content
        except Exception as exc:
            raise ValueError(
                f"Failed to download input.image_url: {exc}"
            )

        if not image_bytes:
            raise ValueError(
                "Downloaded image is empty."
            )

    else:
        if image_b64.startswith("data:"):
            image_b64 = image_b64.split(
                ",",
                1,
            )[1]

        try:
            image_bytes = base64.b64decode(
                image_b64
            )
        except Exception as exc:
            raise ValueError(
                f"Invalid base64 image: {exc}"
            )

    filename = (
        f"runpod_h3_{uuid.uuid4().hex}.png"
    )

    uploaded_filename = upload_image(
        image_bytes,
        filename,
    )

    workflow = build_h3_i2v_workflow(
        image_filename=uploaded_filename,
        prompt=prompt,
        width=width,
        height=height,
        length=length,
        steps=steps,
        seed=seed,
        optional_loras=optional_loras,
    )

    if job_input.get("action") == "h3_first_last_generate":
        last_frame_url = job_input.get("last_frame_url")
        if last_frame_url is not None:
            last_bytes = fit_frame(
                download_frame(last_frame_url), width, height, job_input.get("last_frame_fit")
            )
        else:
            last_frame = job_input.get("last_frame")
            if not isinstance(last_frame, str) or not last_frame:
                raise ValueError("Missing end image.")
            last_bytes = base64.b64decode(last_frame, validate=True)
        last_name = upload_image(last_bytes, f"last_{uuid.uuid4().hex}.png")
        workflow["last_frame_image"] = {"class_type": "LoadImage", "inputs": {"image": last_name}}
        workflow["6"]["inputs"]["last_frame"] = ["last_frame_image", 0]

    prompt_id = queue_prompt(workflow)

    history = wait_for_result(
        prompt_id
    )

    output_files = extract_outputs(
        history
    )

    results = []

    for output in output_files:
        content = download_output(
            output["filename"],
            output.get("subfolder", ""),
            output.get(
                "file_type",
                "output",
            ),
        )

        results.append(
            {
                "type": output["type"],
                "filename":
                    output["filename"],
                "data":
                    base64.b64encode(
                        content
                    ).decode("utf-8"),
            }
        )

    return {
        "prompt_id": prompt_id,
        "outputs": results,
    }



# ============================================================
# H3 video extension
# ============================================================

def _probe_video(path):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-count_frames",
            "-show_entries", "stream=width,height,nb_read_frames,codec_type",
            "-show_entries", "format=duration",
            "-of", "json", path,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise ValueError("The uploaded file does not contain a video stream.")
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float(data.get("format", {}).get("duration", 0) or 0)
    frames = int(video_stream.get("nb_read_frames") or round(duration * 24))
    return {
        "width": int(video_stream["width"]),
        "height": int(video_stream["height"]),
        "frames": frames,
        "duration": duration,
        "has_audio": audio_stream is not None,
    }


def _normalize_video_for_concat(source, destination, width, height):
    info = _probe_video(source)
    video_filter = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
        "fps=24,setsar=1,format=yuv420p"
    )
    cmd = ["ffmpeg", "-y", "-i", source]
    if info["has_audio"]:
        cmd += [
            "-map", "0:v:0", "-map", "0:a:0",
            "-vf", video_filter,
            "-af", "aresample=32000:async=1:first_pts=0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "32000", "-ac", "2",
            "-shortest", "-movflags", "+faststart", destination,
        ]
    else:
        cmd += [
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=32000",
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", video_filter,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "32000", "-ac", "2",
            "-shortest", "-movflags", "+faststart", destination,
        ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=300)


def _read_boundary_rgb(path, at_end):
    import numpy as np
    info = _probe_video(path)
    timestamp = max(0.0, info["duration"] - 0.12) if at_end else 0.08
    cmd = [
        "ffmpeg", "-v", "error", "-ss", str(timestamp), "-i", path,
        "-frames:v", "1", "-vf", "scale=160:90,format=rgb24",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True, timeout=60).stdout
    if len(raw) != 160 * 90 * 3:
        raise ValueError("Unable to decode boundary RGB frame")
    return np.frombuffer(raw, dtype=np.uint8).reshape(90, 160, 3).astype(np.float32) / 255.0


def _log_extension_start_luma(path, label, count=8):
    # Diagnostic only: inspect every decoded frame in the first ~0.33 seconds.
    # No changes to output video, audio, or existing RGB matching.
    import numpy as np
    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-map", "0:v:0", "-frames:v", str(count),
        "-vf", "scale=160:90,format=rgb24",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True, timeout=60).stdout
    frame_size = 160 * 90 * 3
    frames = len(raw) // frame_size
    if frames == 0 or len(raw) % frame_size:
        raise ValueError("Unable to decode extension-start frames")
    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(frames, 90, 160, 3).astype(np.float32) / 255.0
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    luma = pixels @ weights
    means = np.round(luma.mean(axis=(1, 2)), 4).tolist()
    print(f"[H3 EXTEND FRAME] {label} first_{frames}_luma={means}", flush=True)


def _probe_extension_start_rgb(path, count=12):
    """Decode the opening frames once so calibration never samples a flash by timestamp."""
    import numpy as np
    cmd = [
        "ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0",
        "-frames:v", str(count), "-vf", "scale=160:90,format=rgb24",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True, timeout=60).stdout
    size = 160 * 90 * 3
    if len(raw) < 6 * size or len(raw) % size:
        raise ValueError("Insufficient extension frames for seam analysis")
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 90, 160, 3).astype(np.float32) / 255.0


def _read_extension_source_last_rgb(path):
    """Read the final decoded source frame, not a frame at an approximate timestamp."""
    import numpy as np
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0",
         "-vf", "scale=160:90,format=rgb24", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "pipe:1"],
        check=True, capture_output=True, timeout=180,
    ).stdout
    size = 160 * 90 * 3
    if len(raw) < size or len(raw) % size:
        raise ValueError("Cannot inspect final source frame")
    return np.frombuffer(raw[-size:], dtype=np.uint8).reshape(90, 160, 3).astype(np.float32) / 255.0


def _v10_flash_plan(frames, source, label):
    """Locate an exposure-only opening glitch using the actual source end frame."""
    import numpy as np
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    means = (frames @ weights).mean(axis=(1, 2))
    reference_y = source @ weights
    source_mean = float(reference_y.mean())
    reference_std = float(reference_y.std())
    corrs = []
    for frame in frames:
        current_y = frame @ weights
        if min(reference_std, float(current_y.std())) < 0.01:
            corrs.append(0.0)
        else:
            corrs.append(float(np.corrcoef(reference_y.ravel(), current_y.ravel())[0, 1]))
    corrs = np.asarray(corrs, dtype=np.float32)
    peak = int(np.argmax(means[:min(6, len(means))]))
    first_excess = float(means[0] - source_mean)
    peak_excess = float(means[peak] - source_mean)
    print(
        f"[H3 EXTEND FLASH] {label}: v10 scan source={source_mean:.4f} "
        f"first_12={means[:12].round(4).tolist()} "
        f"corr={corrs[:12].round(3).tolist()}", flush=True,
    )
    if float(corrs[0]) < 0.92:
        return None
    residual = False
    if first_excess >= 0.032:
        start = 0
    elif (abs(first_excess) < 0.020 and peak in (1, 2, 3, 4)
          and peak_excess > 0.032
          and bool(np.all(corrs[:peak + 1] > 0.93))):
        start, residual = 1, True
    else:
        return None

    anchor = None
    # A bright three-frame plateau may still be part of a fading flash.
    # Only accept a recovered window at most 0.014 brighter than the source.
    # A slightly darker window is allowed for natural movement / darkening.
    for i in range(max(start + 1, peak + 1 if residual else 1),
                   min(11, len(means) - 2)):
        window = means[i:i + 3]
        window_delta = float(window.mean() - source_mean)
        if (float(np.max(np.abs(np.diff(window)))) >= 0.014
                or window_delta > 0.014 or window_delta < -0.035
                or float(corrs[i]) < 0.72):
            continue
        if max(float(means[k] - window.mean())
               for k in range(start, min(i, 7))) < 0.030:
            continue
        anchor = i
        break
    # v7-style isolated 1-frame flash followed immediately by a normal frame.
    if anchor is None and start == 0 and len(means) > 2:
        if (abs(float(means[1] - source_mean)) < 0.025
                and abs(float(means[2] - source_mean)) < 0.025
                and abs(float(means[1] - means[2])) < 0.018
                and float(corrs[1]) > 0.92
                and float(means[0] - means[1]) > 0.030):
            anchor = 1
    if anchor is None:
        return None

    offsets = []
    # TV-range YUV420p uses 219 luma codes per unit; do not touch U/V chroma.
    # Interpolate *exposure* only; never duplicate frames or change motion.
    for frame_i in range(start, anchor):
        fraction = (frame_i - start) / (anchor - start)
        target = source_mean * (1.0 - fraction) + float(means[anchor]) * fraction
        y_offset = int(round((target - float(means[frame_i])) * 219))
        if abs(y_offset) > 48:
            return None
        offsets.append(y_offset)
    return {
        "start": start, "anchor": anchor, "offsets": offsets,
        "source_mean": source_mean, "recovery_mean": float(means[anchor]),
    }


def _v10_rgb_safe(frames):
    """Allow legacy v5 RGB matching only for a brief, recovered two-frame flash."""
    import numpy as np
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    means = (frames @ weights).mean(axis=(1, 2))
    if len(means) < 10:
        return False
    baseline = float(np.median(means[2:5]))
    later = float(np.median(means[6:9]))
    return bool(
        float(means[:2].mean() - baseline) > 0.035
        and abs(float(means[2] - np.median(means[3:6]))) < 0.015
        and abs(baseline - later) < 0.018
    )

def _match_extension_boundary(original_path, segment_path, temp_dir):
    # Only correct a visually corresponding boundary; never grade source video.
    import numpy as np
    try:
        _log_extension_start_luma(segment_path, "raw")
    except Exception as exc:
        print(f"[H3 EXTEND FRAME] raw scan failed: {exc}", flush=True)
    frames = _probe_extension_start_rgb(segment_path, count=14)
    original = _read_extension_source_last_rgb(original_path)
    if not _v10_rgb_safe(frames):
        print(
            "[H3 EXTEND COLOR] v10 global RGB skipped: "
            "not a recovered v5-like two-frame flash; preserving generated color",
            flush=True,
        )
        return segment_path
    generated = frames[2]
    print("[H3 EXTEND COLOR] v10 v5-like RGB anchor=2", flush=True)
    gray_weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    orig_luma = original @ gray_weights
    gen_luma = generated @ gray_weights
    orig_std, gen_std = float(orig_luma.std()), float(gen_luma.std())
    corr = float(np.corrcoef(orig_luma.ravel(), gen_luma.ravel())[0, 1]) if min(orig_std, gen_std) > 0.01 else 0.0
    delta = float(gen_luma.mean() - orig_luma.mean())
    print(
        f"[H3 EXTEND COLOR] original_mean={orig_luma.mean():.4f} "
        f"segment_mean={gen_luma.mean():.4f} delta={delta:.4f} "
        f"correlation={corr:.4f} original_std={orig_std:.4f} "
        f"segment_std={gen_std:.4f}", flush=True,
    )
    if not np.isfinite(corr) or corr < 0.75:
        print("[H3 EXTEND COLOR] Skipped: boundary images differ too much", flush=True)
        return segment_path

    # Match channel black/white levels using robust percentiles. RGB matching
    # addresses lifted blacks and color casts that a global brightness filter misses.
    orig_low = np.percentile(original, 10, axis=(0, 1))
    orig_high = np.percentile(original, 90, axis=(0, 1))
    gen_low = np.percentile(generated, 10, axis=(0, 1))
    gen_high = np.percentile(generated, 90, axis=(0, 1))
    gains = np.clip((orig_high - orig_low) / np.maximum(gen_high - gen_low, 0.05), 0.82, 1.18)
    offsets = np.clip(orig_low - gains * gen_low, -0.14, 0.14)
    if float(np.max(np.abs(gains - 1))) < 0.015 and float(np.max(np.abs(offsets))) < 0.012:
        print("[H3 EXTEND COLOR] Skipped: RGB levels already match", flush=True)
        return segment_path
    # lutrgb maps each channel without changing the source or the audio.
    lut = ":".join(
        f"{channel}='clip(val*{float(gain):.6f}+{float(offset)*255:.6f},0,255)'"
        for channel, gain, offset in zip(("r", "g", "b"), gains, offsets)
    )
    corrected_path = os.path.join(temp_dir, "color_matched_segment.mp4")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", segment_path,
            "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", f"format=rgb24,lutrgb={lut},format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "16",
            "-pix_fmt", "yuv420p", "-c:a", "copy",
            "-movflags", "+faststart", corrected_path,
        ],
        check=True, capture_output=True, text=True, timeout=300,
    )
    try:
        _log_extension_start_luma(corrected_path, "corrected")
    except Exception as exc:
        print(f"[H3 EXTEND FRAME] corrected scan failed: {exc}", flush=True)
    print(
        "[H3 EXTEND COLOR] RGB match applied "
        f"gain={gains.tolist()} offset={offsets.tolist()}", flush=True,
    )
    return corrected_path


def _v11_fade_flash_plan(frames, source):
    """Detect a strongly source-correlated, 4-10 frame fading exposure flash.

    This is deliberately a narrow fallback to v10: normal motion or a new
    lighting condition must not be flattened simply to match mean luminance.
    """
    import numpy as np
    if len(frames) < 11:
        return None
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    means = (frames @ weights).mean(axis=(1, 2))
    reference = source @ weights
    source_mean = float(reference.mean())
    source_std = float(reference.std())
    if source_std < 0.01:
        return None

    corrs = []
    for frame in frames[:3]:
        current = frame @ weights
        if float(current.std()) < 0.01:
            return None
        corrs.append(float(np.corrcoef(reference.ravel(), current.ravel())[0, 1]))
    if not (
        float(means[0] - source_mean) >= 0.07
        and corrs[0] >= 0.955
        and corrs[1] >= 0.90
        and corrs[2] >= 0.74
    ):
        return None

    early_drops = np.diff(means[:5])
    if not (
        bool(np.all(early_drops < 0.012))
        and float(means[0] - means[2]) > 0.035
        and float(means[0] - means[4]) > 0.065
        and int(np.count_nonzero(early_drops < -0.006)) >= 3
        and float(np.max(early_drops)) < 0.009
    ):
        return None

    anchor = None
    for i in range(4, min(11, len(means) - 2)):
        window = means[i:i + 3]
        if (
            float(np.ptp(window)) > 0.018
            or abs(float(np.median(window) - source_mean)) > 0.035
            or float(means[i] - source_mean) > 0.021
            or float(means[i] - means[0]) > -0.065
            or bool(np.any(means[1:i] < means[i] - 0.028))
            or bool(np.any(np.diff(means[:i + 1]) > 0.014))
        ):
            continue
        anchor = i
        break
    if anchor is None:
        return None

    offsets = []
    for i in range(anchor):
        target = source_mean + (float(means[anchor]) - source_mean) * i / anchor
        offset = int(round((target - float(means[i])) * 219))
        if abs(offset) > 40:
            return None
        offsets.append(offset)
    print(
        f"[H3 EXTEND FLASH] v11 gradual fade confirmed: "
        f"source={source_mean:.4f} first_12={means[:12].round(4).tolist()} "
        f"first_corr={[round(c, 3) for c in corrs]} "
        f"anchor={anchor} offsets={offsets}",
        flush=True,
    )
    return {
        "start": 0, "anchor": anchor, "offsets": offsets,
        "source_mean": source_mean, "recovery_mean": float(means[anchor]),
    }


def _repair_extension_start_flash(segment_path, temp_dir, label, original_path=None):
    """Adjust only the Y plane before exposure recovery, preserving v5 motion."""
    if original_path is None:
        return segment_path
    frames = _probe_extension_start_rgb(segment_path, count=18)
    source = _read_extension_source_last_rgb(original_path)
    plan = _v10_flash_plan(frames, source, label)
    version = "v10"
    if plan is None:
        plan = _v11_fade_flash_plan(frames, source)
        version = "v11"
    if plan is None:
        print(
            f"[H3 EXTEND FLASH] {label}: v10/v11 no confirmed exposure flash; unchanged",
            flush=True,
        )
        return segment_path
    start, anchor, offsets = plan["start"], plan["anchor"], plan["offsets"]
    filters = [
        f"lutyuv=y='clip(val+{offset},16,235)':enable='eq(n\\,{i})'"
        for i, offset in enumerate(offsets, start=start)
    ]
    result = os.path.join(temp_dir, f"flash_repaired_{label}.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-i", segment_path, "-map", "0:v:0", "-map", "0:a:0?",
         "-vf", ",".join(filters), "-c:v", "libx264", "-preset", "medium",
         "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "copy",
         "-movflags", "+faststart", result],
        check=True, capture_output=True, text=True, timeout=300,
    )
    print(
        f"[H3 EXTEND FLASH] {label}: {version} Y-only repair applied "
        f"frames={start}..{anchor-1} offsets={offsets} "
        f"source={plan['source_mean']:.4f} recovery={plan['recovery_mean']:.4f}; "
        f"remaining motion and chroma unchanged",
        flush=True,
    )
    _log_extension_start_luma(result, f"{label} post_repair")
    return result

def _concat_extended_video(original_path, segment_path, output_path):
    # Normalize both streams inside a single filter graph. This avoids
    # separately re-encoding the generated segment before the final MP4.
    info = _probe_video(original_path)
    seg_info = _probe_video(segment_path)
    width, height = info["width"], info["height"]
    video_filter = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
        "fps=24,setsar=1,format=yuv420p,setpts=PTS-STARTPTS"
    )
    cmd = ["ffmpeg", "-y", "-i", original_path, "-i", segment_path]
    # Add a silence source only when the relevant input has no audio.
    silence_inputs = {}
    for idx, stream_info in enumerate((info, seg_info)):
        if not stream_info["has_audio"]:
            silence_inputs[idx] = 2 + len(silence_inputs)
            cmd += ["-f", "lavfi", "-i",
                    "anullsrc=channel_layout=stereo:sample_rate=32000"]
    filters = [
        f"[0:v:0]{video_filter}[v0]",
        f"[1:v:0]{video_filter}[v1]",
    ]
    for idx, stream_info in enumerate((info, seg_info)):
        duration = stream_info["duration"]
        source = f"{idx}:a:0" if stream_info["has_audio"] else f"{silence_inputs[idx]}:a:0"
        filters.append(
            f"[{source}]aresample=32000:async=1:first_pts=0,"
            "aformat=sample_rates=32000:channel_layouts=stereo,"
            f"apad,atrim=duration={duration},asetpts=PTS-STARTPTS[a{idx}]"
        )
    filters.append("[v0][a0][v1][a1]concat=n=2:v=1:a=1[outv][outa]")
    cmd += [
        "-filter_complex", ";".join(filters),
        "-map", "[outv]", "-map", "[outa]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "32000", "-ac", "2",
        "-movflags", "+faststart", output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=600)


def build_h3_extend_workflow(video_filename, prompt, length, skip_first_frames,
                             frame_load_cap, steps=DEFAULT_STEPS, seed=None,
                             optional_loras=None):
    if seed is None:
        seed = int.from_bytes(os.urandom(8), "big") % 10_000_000_000

    workflow = {
        "1": {
            "class_type": "VHS_LoadVideo",
            "inputs": {
                "video": video_filename,
                "force_rate": 24,
                "custom_width": 0,
                "custom_height": 0,
                "frame_load_cap": frame_load_cap,
                "skip_first_frames": skip_first_frames,
                "select_every_nth": 1,
                "format": "AnimateDiff",
            },
        },
        "2": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": H3_MODEL_NAMES["diffusion_model"], "weight_dtype": "default"},
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": H3_MODEL_NAMES["text_encoder"], "type": "minimax", "device": "default"},
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": H3_MODEL_NAMES["video_vae"]},
        },
        "5": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": H3_MODEL_NAMES["audio_vae"]},
        },
        "6": {
            "class_type": "MiniMaxH3EncodeAVPatched",
            "inputs": {
                "vae": ["4", 0],
                "images": ["1", 0],
                "audio_vae": ["5", 0],
                "audio": ["1", 2],
            },
        },
        "7": {
            "class_type": "MiniMaxH3VideoExtendPatched",
            "inputs": {
                "clip": ["3", 0],
                "vae": ["4", 0],
                "context_latent": ["6", 0],
                "audio_vae": ["5", 0],
                "prompt": prompt,
                "length": length,
                "context_frames": 4,
                "pin_last_frame": True,
            },
        },
        "8": {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {
                "model": ["2", 0],
                "shift_video": DEFAULT_SHIFT_VIDEO,
                "shift_audio": DEFAULT_SHIFT_AUDIO,
            },
        },
        "9": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["8", 0],
                "lora_name": H3_MODEL_NAMES["turbo_lora"],
                "strength_model": DEFAULT_LORA_STRENGTH,
            },
        },
        "10": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "res_multistep"},
        },
        "11": {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": ["9", 0],
                "scheduler": "simple",
                "steps": steps,
                "denoise": 1.0,
            },
        },
        "12": {
            "class_type": "BasicGuider",
            "inputs": {"model": ["9", 0], "conditioning": ["7", 0]},
        },
        "13": {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": seed},
        },
        "14": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["13", 0],
                "guider": ["12", 0],
                "sampler": ["10", 0],
                "sigmas": ["11", 0],
                "latent_image": ["7", 1],
            },
        },
        "15": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["14", 0], "vae": ["4", 0]},
        },
        "16": {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["14", 0], "vae": ["5", 0]},
        },
        "17": {
            "class_type": "CreateVideo",
            "inputs": {"images": ["15", 0], "audio": ["16", 0], "fps": 24, "bit_depth": 8},
        },
        "18": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["17", 0],
                "filename_prefix": f"video/H3_Extend_{uuid.uuid4().hex}",
                "format": "mp4",
                "codec": "h264",
            },
        },
    }

    if optional_loras:
        previous_model_node = "9"
        next_node_id = 19
        for lora in optional_loras:
            node_id = str(next_node_id)
            workflow[node_id] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": [previous_model_node, 0],
                    "lora_name": lora["lora_name"],
                    "strength_model": lora["strength"],
                },
            }
            previous_model_node = node_id
            next_node_id += 1
        workflow["11"]["inputs"]["model"] = [previous_model_node, 0]
        workflow["12"]["inputs"]["model"] = [previous_model_node, 0]

    return workflow


def h3_extend_generate(job_input):
    ensure_comfyui()
    prompt = str(job_input.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("Missing input.prompt.")

    try:
        extend_seconds = int(job_input.get("extend_seconds", 5))
    except (TypeError, ValueError):
        raise ValueError("input.extend_seconds must be 3, 5, 8, or 10.")
    if extend_seconds not in (3, 5, 8, 10):
        raise ValueError("input.extend_seconds must be 3, 5, 8, or 10.")

    video_b64 = job_input.get("video")
    video_url = job_input.get("video_url")
    if not video_b64 and not video_url:
        raise ValueError("Missing input.video (base64 MP4) or input.video_url.")

    if video_url:
        if not str(video_url).startswith(("https://", "http://")):
            raise ValueError("input.video_url must start with http:// or https://")
        response = requests.get(video_url, timeout=90, allow_redirects=True)
        response.raise_for_status()
        video_bytes = response.content
    else:
        if video_b64.startswith("data:"):
            video_b64 = video_b64.split(",", 1)[1]
        try:
            video_bytes = base64.b64decode(video_b64, validate=True)
        except Exception as exc:
            raise ValueError(f"Invalid base64 video: {exc}")

    if not video_bytes:
        raise ValueError("Uploaded video is empty.")

    job_id = uuid.uuid4().hex
    input_name = f"runpod_h3_extend_{job_id}.mp4"
    input_path = os.path.join(COMFYUI_DIR, "input", input_name)
    temp_dir = os.path.join("/workspace", f"h3_extend_{job_id}")
    os.makedirs(os.path.dirname(input_path), exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)

    try:
        with open(input_path, "wb") as video_file:
            video_file.write(video_bytes)

        # Keep the uploaded source untouched for final concatenation.
        # The normalized copy is only for H3 context encoding.
        original_path = os.path.join(temp_dir, "original_source.mp4")
        with open(original_path, "wb") as original_file:
            original_file.write(video_bytes)

        # Normalize only the extension input: H3 requires dimensions divisible by
        # 32. Preserve aspect ratio and pad to the nearest compatible dimensions.
        raw_info = _probe_video(input_path)
        print(f"[H3 EXTEND] original source: {raw_info}", flush=True)
        if raw_info["frames"] < 5:
            raise ValueError("The input video is too short for MiniMax H3 extension.")

        target_width = max(32, round(raw_info["width"] / 32) * 32)
        target_height = max(32, round(raw_info["height"] / 32) * 32)
        normalized_path = os.path.join(temp_dir, "h3_context_normalized.mp4")
        vf = (
            f"scale={target_width}:{target_height}:force_original_aspect_ratio=decrease,"
            f"pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/2,"
            "setsar=1,fps=24,format=yuv420p"
        )
        normalize_cmd = ["ffmpeg", "-y", "-i", input_path]
        if raw_info["has_audio"]:
            normalize_cmd += ["-map", "0:v:0", "-map", "0:a:0"]
        else:
            normalize_cmd += [
                "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=32000",
                "-map", "0:v:0", "-map", "1:a:0",
            ]
        normalize_cmd += [
            "-vf", vf,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "32000", "-ac", "2",
            "-shortest", "-movflags", "+faststart", normalized_path,
        ]
        subprocess.run(
            normalize_cmd,
            check=True, capture_output=True, text=True, timeout=300,
        )
        os.replace(normalized_path, input_path)
        info = _probe_video(input_path)

        # H3 frame counts must be 17n+5. Select the largest compatible trailing
        # context up to 124 frames instead of rejecting otherwise usable videos.
        frame_load_cap = min(124, info["frames"])
        frame_load_cap -= (frame_load_cap - 5) % 17
        if frame_load_cap < 5:
            raise ValueError("The input video is too short for MiniMax H3 extension.")
        skip_first_frames = max(0, info["frames"] - frame_load_cap)

        prompt, optional_loras, added_triggers = resolve_optional_loras(job_input, prompt)
        log_lora_selection("EXTEND", optional_loras, added_triggers)
        steps = int(job_input.get("steps", DEFAULT_STEPS))
        seed = job_input.get("seed")
        if seed is not None:
            seed = int(seed)

        workflow = build_h3_extend_workflow(
            video_filename=input_name,
            prompt=prompt,
            length=max(5, round(extend_seconds * 24)) +
                   (5 - (max(5, round(extend_seconds * 24)) % 17)) % 17,
            skip_first_frames=skip_first_frames,
            frame_load_cap=frame_load_cap,
            steps=steps,
            seed=seed,
            optional_loras=optional_loras,
        )
        prompt_id = queue_prompt(workflow)
        history = wait_for_result(prompt_id, timeout=1800)
        output_files = extract_outputs(history)
        print(
            "[H3 EXTEND] SaveVideo node output:",
            json.dumps(history.get("outputs", {}).get("18", {}), ensure_ascii=False, default=str)[:8000],
            flush=True,
        )
        segment = next(
            (
                item
                for item in output_files
                if item.get("filename", "").lower().endswith(".mp4")
            ),
            None,
        )
        if segment is None:
            raise RuntimeError(
                f"H3 extension completed without producing an MP4 video. Outputs: {output_files}"
            )
        segment_path = os.path.join(
            COMFYUI_DIR, "output", segment.get("subfolder", ""), segment["filename"]
        )
        if not os.path.isfile(segment_path):
            raise RuntimeError(f"Generated extension segment was not found: {segment_path}")

        combined_path = os.path.join(temp_dir, "extended_video.mp4")
        print(f"[H3 EXTEND] generated segment: {_probe_video(segment_path)}", flush=True)
        # A diagnostic-only opt-out is available for controlled A/B testing.
        if job_input.get("extension_color_match", True):
            try:
                segment_path = _match_extension_boundary(
                    original_path, segment_path, temp_dir,
                )
            except Exception as exc:
                print(f"[H3 EXTEND COLOR] Analysis failed, preserving unmodified segment: {exc}", flush=True)
        if job_input.get("extension_flash_repair", False):
            try:
                segment_path = _repair_extension_start_flash(segment_path, temp_dir, "corrected", original_path)
            except Exception as exc:
                print(f"[H3 EXTEND FLASH] corrected repair failed: {exc}", flush=True)
        _concat_extended_video(original_path, segment_path, combined_path)
        print(f"[H3 EXTEND] combined output: {_probe_video(combined_path)}", flush=True)
        with open(combined_path, "rb") as result_file:
            combined_bytes = result_file.read()
        outputs = [{
            "type": "videos",
            "filename": f"MiniMax_H3_Extended_{job_id}.mp4",
            "data": base64.b64encode(combined_bytes).decode("utf-8"),
        }]
        # Optional controlled A/B: both files use the SAME generated H3 segment.
        # No second model inference, no change to default Studio behavior.
        if job_input.get("extension_compare_rgb", False):
            raw_combined_path = os.path.join(temp_dir, "extended_no_rgb.mp4")
            raw_segment_path = os.path.join(
                COMFYUI_DIR, "output", segment.get("subfolder", ""), segment["filename"]
            )
            if job_input.get("extension_flash_repair", False):
                try:
                    raw_segment_path = _repair_extension_start_flash(raw_segment_path, temp_dir, "raw", original_path)
                except Exception as exc:
                    print(f"[H3 EXTEND FLASH] raw repair failed: {exc}", flush=True)
            _concat_extended_video(original_path, raw_segment_path, raw_combined_path)
            with open(raw_combined_path, "rb") as raw_file:
                outputs.append({
                    "type": "videos",
                    "filename": f"MiniMax_H3_Extended_NO_RGB_{job_id}.mp4",
                    "data": base64.b64encode(raw_file.read()).decode("utf-8"),
                })
            print("[H3 EXTEND COLOR] A/B comparison: RGB-corrected and uncorrected outputs from one generation", flush=True)

        # RunPod rejects oversized job-done JSON with HTTP 400 *after* inference
        # succeeds. Preserve video quality: prefer the corrected output rather
        # than recompressing both videos, and keep a small margin below 20 MB.
        MAX_RUNPOD_INLINE_RESULT_BYTES = 19_500_000
        output_base64_bytes = sum(len(item["data"]) for item in outputs)
        print(
            f"[H3 EXTEND RETURN] files={len(outputs)} "
            f"mp4_bytes={[len(item['data']) * 3 // 4 for item in outputs]} "
            f"base64_bytes={output_base64_bytes} "
            f"safe_limit={MAX_RUNPOD_INLINE_RESULT_BYTES}",
            flush=True,
        )
        comparison_omitted = False
        if len(outputs) > 1 and output_base64_bytes + 4096 > MAX_RUNPOD_INLINE_RESULT_BYTES:
            comparison_omitted = True
            print(
                "[H3 EXTEND RETURN] RGB A/B pair exceeds RunPod inline safety "
                "limit. Returning only RGB-corrected video without recompression; "
                "RGB-uncorrected comparison file omitted.",
                flush=True,
            )
            outputs = outputs[:1]
            output_base64_bytes = len(outputs[0]["data"])
        if output_base64_bytes + 4096 > MAX_RUNPOD_INLINE_RESULT_BYTES:
            print(
                "[H3 EXTEND RETURN] Even single output exceeds inline safety "
                "limit. External R2/S3 output is required for this size.",
                flush=True,
            )
            return {
                "status": "error",
                "error": "Extended MP4 exceeds the RunPod inline return limit. "
                         "Use external R2/S3 output for larger videos.",
                "error_type": "OutputTooLarge",
                "output_base64_bytes": output_base64_bytes,
            }
        return {
            "status": "ok",
            "prompt_id": prompt_id,
            "extend_seconds_requested": extend_seconds,
            "extension_frames": workflow["7"]["inputs"]["length"],
            "original_duration_seconds": round(info["duration"], 3),
            "outputs": outputs,
            "comparison_omitted_due_to_size": comparison_omitted,
        }
    finally:
        for path in (input_path,):
            try:
                os.remove(path)
            except OSError:
                pass
        try:
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception:
            pass


# ============================================================
# Generic workflow
# ============================================================

def run_workflow(
    workflow,
    image_bytes=None,
    image_filename="input.png",
    image_node_id=None,
    image_input_name=None,
    prompt_node_id=None,
    prompt_input_name=None,
    prompt_text=None,
    overrides=None,
):
    ensure_comfyui()

    workflow = json.loads(
        json.dumps(workflow)
    )

    if image_bytes is not None:
        uploaded_name = upload_image(
            image_bytes,
            image_filename,
        )

        if (
            image_node_id is not None
            and image_input_name is not None
        ):
            workflow[
                str(image_node_id)
            ][
                "inputs"
            ][
                image_input_name
            ] = uploaded_name

    if (
        prompt_text is not None
        and prompt_node_id is not None
        and prompt_input_name is not None
    ):
        workflow[
            str(prompt_node_id)
        ][
            "inputs"
        ][
            prompt_input_name
        ] = prompt_text

    if overrides:
        for node_id, values in overrides.items():
            node_id = str(node_id)

            if node_id not in workflow:
                raise KeyError(
                    f"Workflow node not found: "
                    f"{node_id}"
                )

            for key, value in values.items():
                workflow[
                    node_id
                ][
                    "inputs"
                ][key] = value

    prompt_id = queue_prompt(
        workflow
    )

    history = wait_for_result(
        prompt_id
    )

    output_files = extract_outputs(
        history
    )

    results = []

    for output in output_files:
        content = download_output(
            output["filename"],
            output.get("subfolder", ""),
            output.get(
                "file_type",
                "output",
            ),
        )

        results.append(
            {
                "type": output["type"],
                "filename":
                    output["filename"],
                "data":
                    base64.b64encode(
                        content
                    ).decode("utf-8"),
            }
        )

    return {
        "prompt_id": prompt_id,
        "outputs": results,
    }


# ============================================================
# Main handler
# ============================================================

@monitor_generation_memory
def handler(event):
    try:
        input_data = event.get(
            "input",
            {},
        )

        action = input_data.get(
            "action",
            "generate",
        )

        if action == "health":
            return health_check()

        if action == "h3_check":
            return h3_check()

        if action == "h3_ref2va_check":
            from ref2va_handler import ref2va_check
            ensure_comfyui()
            return ref2va_check(comfy_get, COMFYUI_DIR)

        if action == "h3_ref2va_generate":
            from ref2va_handler import generate_ref2va
            ensure_comfyui()
            return generate_ref2va(
                input_data,
                upload_image=upload_image,
                queue_prompt=queue_prompt,
                wait_for_result=wait_for_result,
                extract_outputs=extract_outputs,
                download_output=download_output,
                comfy_dir=COMFYUI_DIR,
                resolve_loras=resolve_optional_loras,
            )

        if action in {"h3_generate", "h3_first_last_generate"}:
            return h3_generate(
                input_data
            )

        if action == "h3_t2v_generate":
            return h3_t2v_generate(
                input_data
            )

        if action == "h3_extend_generate":
            return h3_extend_generate(input_data)

        if action == "generate":
            workflow = input_data.get(
                "workflow"
            )

            if workflow is None:
                raise ValueError(
                    "workflow is required"
                )

            image_bytes = None

            image_base64 = input_data.get(
                "image"
            )

            if image_base64:
                if image_base64.startswith(
                    "data:"
                ):
                    image_base64 = (
                        image_base64.split(
                            ",",
                            1,
                        )[1]
                    )

                image_bytes = (
                    base64.b64decode(
                        image_base64
                    )
                )

            return run_workflow(
                workflow=workflow,
                image_bytes=image_bytes,
                image_filename=input_data.get(
                    "image_filename",
                    "input.png",
                ),
                image_node_id=input_data.get(
                    "image_node_id"
                ),
                image_input_name=input_data.get(
                    "image_input_name"
                ),
                prompt_node_id=input_data.get(
                    "prompt_node_id"
                ),
                prompt_input_name=input_data.get(
                    "prompt_input_name"
                ),
                prompt_text=input_data.get(
                    "prompt"
                ),
                overrides=input_data.get(
                    "overrides"
                ),
            )

        raise ValueError(
            f"Unknown action: {action}"
        )

    except Exception as e:
        print(
            f"Handler error: "
            f"{type(e).__name__}: {e}",
            flush=True,
        )

        return {
            "status": "error",
            "error": str(e),
            "error_type": type(e).__name__,
        }


# ============================================================
# RunPod Serverless
# ============================================================

if __name__ == "__main__":
    print(
        "Starting ComfyUI...",
        flush=True,
    )

    start_comfyui()

    wait_for_comfyui()

    print(
        "[H3 EXTEND] revision=v11-gradual-fade-preview "
        "flash=v10+v11; RunPod inline result guard=19.5MB",
        flush=True,
    )
    print(
        "Starting RunPod Serverless handler...",
        flush=True,
    )

    runpod.serverless.start(
        {
            "handler": handler
        }
    )
