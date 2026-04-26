"""
EchoMimicV3 Flash: audio-driven portrait animation.

Public API:
  load_models(...)           -> dict  – load all model weights onto GPU
  generate_video(models, image_path, audio_path, save_path, **kwargs) -> str
                                      – synthesise an audio-driven video from a
                                        reference image and audio file
  generate(args)             -> str   – convenience: load_models + generate_video

CLI:
  python generate_echomimic.py --image face.jpg --audio speech.wav --output out.mp4

Note: importing this module inserts the EchoMimicV3 repo root into sys.path so
that `from src.xxx` imports resolve correctly regardless of working directory.
"""

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

_ECHOMIMIC_ROOT = Path(__file__).resolve().parent
if str(_ECHOMIMIC_ROOT) not in sys.path:
    sys.path.insert(0, str(_ECHOMIMIC_ROOT))

import librosa
import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from einops import rearrange
from moviepy import AudioFileClip, VideoFileClip
from omegaconf import OmegaConf
from PIL import Image
from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor
import pyloudnorm as pyln

from src.cache_utils import get_teacache_coefficients
from src.dist import set_multi_gpus_devices
from src.fm_solvers import FlowDPMSolverMultistepScheduler
from src.fm_solvers_unipc import FlowUniPCMultistepScheduler
from src.pipeline_wan_fun_inpaint_audio_2512 import WanFunInpaintAudioPipeline
from src.utils import filter_kwargs, get_image_to_video_latent2, save_videos_grid
from src.wan_image_encoder import CLIPModel
from src.wan_text_encoder import WanT5EncoderModel
from src.wan_transformer3d_audio_2512 import WanTransformerAudioMask3DModel as WanTransformer
from src.wan_vae import AutoencoderKLWan
from src.wav2vec2 import Wav2Vec2Model

_DEFAULT_MODEL_DIR = os.environ.get(
    "ECHOMIMIC_MODEL_DIR", "/fsx/shared/users/landz/models/Echomimic"
)
# config/config.yaml is present when running from the repo but not when the
# package is installed into a worker virtualenv.  The dict below mirrors the
# file so load_models() works in both cases.
_DEFAULT_CONFIG_PATH = str(_ECHOMIMIC_ROOT / "config" / "config.yaml")
_BUNDLED_CONFIG = {
    "format": "civitai",
    "pipeline": "Wan",
    "transformer_additional_kwargs": {
        "transformer_subpath": "./",
        "dict_mapping": {"in_dim": "in_channels", "dim": "hidden_size"},
    },
    "vae_kwargs": {
        "vae_subpath": "Wan2.1_VAE.pth",
        "temporal_compression_ratio": 4,
        "spatial_compression_ratio": 8,
    },
    "text_encoder_kwargs": {
        "text_encoder_subpath": "models_t5_umt5-xxl-enc-bf16.pth",
        "tokenizer_subpath": "google/umt5-xxl",
        "text_length": 512,
        "vocab": 256384,
        "dim": 4096,
        "dim_attn": 4096,
        "dim_ffn": 10240,
        "num_heads": 64,
        "num_layers": 24,
        "num_buckets": 32,
        "shared_pos": False,
        "dropout": 0.0,
    },
    "scheduler_kwargs": {
        "scheduler_subpath": None,
        "num_train_timesteps": 1000,
        "shift": 5.0,
        "use_dynamic_shifting": False,
        "base_shift": 0.5,
        "max_shift": 1.15,
        "base_image_seq_len": 256,
        "max_image_seq_len": 4096,
    },
    "image_encoder_kwargs": {
        "image_encoder_subpath": "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
    },
}
_DEFAULT_PROMPT = "A person is speaking."
_DEFAULT_NEGATIVE_PROMPT = (
    "Gesture is bad. Gesture is unclear. Strange and twisted hands. Bad hands. "
    "Bad fingers. Unclear and blurry hands. Unclear gestures, broken hands, "
    "fused fingers. 手指融合，"
)

_SCHEDULER_MAP = {
    "Flow": FlowMatchEulerDiscreteScheduler,
    "Flow_Unipc": FlowUniPCMultistepScheduler,
    "Flow_DPM++": FlowDPMSolverMultistepScheduler,
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_sample_size(pil_img, sample_size):
    w, h = pil_img.size
    if sample_size[0] * sample_size[1] < w * h:
        ratio = math.sqrt(w * h / sample_size[0] / sample_size[1])
        w = w / ratio // 16 * 16
        h = h / ratio // 16 * 16
    else:
        w = w // 16 * 16
        h = h // 16 * 16
    return [int(h), int(w)]


def _loudness_norm(audio_array, sr=16000, lufs=-23):
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(audio_array)
    if abs(loudness) > 100:
        return audio_array
    return pyln.normalize.loudness(audio_array, loudness, lufs)


def _get_audio_embed(mel_input, feature_extractor, encoder, video_length, sr=16000, fps=25, device="cpu"):
    audio_feature = np.squeeze(feature_extractor(mel_input, sampling_rate=sr).input_values)
    audio_feature = torch.from_numpy(audio_feature).float().to(device)
    audio_feature = audio_feature.unsqueeze(0)
    with torch.no_grad():
        embeddings = encoder(audio_feature, seq_len=int(video_length), output_hidden_states=True)
    audio_emb = torch.stack(embeddings.hidden_states[1:], dim=1).squeeze(0)
    audio_emb = rearrange(audio_emb, "b s d -> s b d")
    return audio_emb.cpu().detach()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_models(
    model_dir: str = None,
    config_path: str = None,
    weight_dtype: str = "bfloat16",
    sampler_name: str = "Flow_Unipc",
    ulysses_degree: int = 1,
    ring_degree: int = 1,
    fsdp_dit: bool = False,
    enable_teacache: bool = True,
    teacache_threshold: float = 0.1,
    num_skip_start_steps: int = 5,
    num_inference_steps: int = 8,
) -> dict:
    """Load all EchoMimicV3 Flash model weights and return a model bundle dict.

    Args:
        model_dir:            Echomimic model root.  Must contain:
                                Wan2.1-Fun-V1.1-1.3B-InP/
                                flash/chinese-wav2vec2-base/
                                flash/transformer/diffusion_pytorch_model.safetensors
                              Defaults to $ECHOMIMIC_MODEL_DIR or
                              /fsx/.../Echomimic.
        config_path:          Path to config.yaml (default: config/config.yaml
                              next to this file).
        weight_dtype:         "bfloat16" (default) or "float16".
        sampler_name:         "Flow_Unipc" (default), "Flow", or "Flow_DPM++".
        ulysses_degree / ring_degree: Multi-GPU parallelism degrees.
        fsdp_dit:             Shard the transformer with FSDP.
        enable_teacache:      Enable TeaCache acceleration.
        teacache_threshold:   TeaCache threshold (0.0–0.1 recommended).
        num_skip_start_steps: Steps at the start that skip TeaCache.
        num_inference_steps:  Diffusion steps (used for TeaCache init; also
                              stored in the bundle as the default for
                              generate_video).

    Returns:
        dict with keys: pipeline, audio_encoder, wav2vec_feature_extractor,
        device, weight_dtype, vae, model_dir, num_inference_steps.
    """
    if model_dir is None:
        model_dir = _DEFAULT_MODEL_DIR
    if config_path is None:
        config_path = _DEFAULT_CONFIG_PATH

    torch_dtype = torch.bfloat16 if weight_dtype == "bfloat16" else torch.float16

    # Wan2.1 base model lives at the root of model_dir; flash-specific weights
    # (transformer checkpoint and wav2vec) are in the flash/ subdirectory.
    base_model_path = os.path.join(model_dir, "Wan2.1-Fun-V1.1-1.3B-InP")
    transformer_ckpt = os.path.join(model_dir, "flash", "transformer", "diffusion_pytorch_model.safetensors")
    wav2vec_dir = os.path.join(model_dir, "flash", "chinese-wav2vec2-base")

    if config_path and Path(config_path).exists():
        config = OmegaConf.load(config_path)
    else:
        config = OmegaConf.create(_BUNDLED_CONFIG)
    device = set_multi_gpus_devices(ulysses_degree, ring_degree)

    # Audio encoder (kept on CPU; small model)
    print(f"Loading audio encoder from {wav2vec_dir}")
    audio_encoder = Wav2Vec2Model.from_pretrained(wav2vec_dir, local_files_only=True).to("cpu")
    audio_encoder.feature_extractor._freeze_parameters()
    wav2vec_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(wav2vec_dir, local_files_only=True)

    # Transformer: load base Wan2.1 weights, then overlay EchoMimic audio weights
    transformer_subpath = config["transformer_additional_kwargs"].get("transformer_subpath", "transformer")
    print(f"Loading transformer from {base_model_path}/{transformer_subpath}")
    transformer = WanTransformer.from_pretrained(
        os.path.join(base_model_path, transformer_subpath),
        transformer_additional_kwargs=OmegaConf.to_container(config["transformer_additional_kwargs"]),
        low_cpu_mem_usage=not fsdp_dit,
        torch_dtype=torch_dtype,
    )
    print(f"Loading EchoMimic flash weights from {transformer_ckpt}")
    from safetensors.torch import load_file
    state_dict = load_file(transformer_ckpt)
    state_dict = state_dict.get("state_dict", state_dict)
    m, u = transformer.load_state_dict(state_dict, strict=False)
    print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")

    # VAE
    print("Loading VAE...")
    vae = AutoencoderKLWan.from_pretrained(
        os.path.join(base_model_path, config["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
    ).to(torch_dtype)

    # Text encoder + tokenizer
    print("Loading text encoder...")
    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(base_model_path, config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")),
    )
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(base_model_path, config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
        additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=torch_dtype,
    ).eval()

    # CLIP image encoder
    print("Loading CLIP image encoder...")
    clip_image_encoder = CLIPModel.from_pretrained(
        os.path.join(base_model_path, config["image_encoder_kwargs"].get("image_encoder_subpath", "image_encoder")),
    ).to(torch_dtype).eval()

    # Scheduler
    ChosenScheduler = _SCHEDULER_MAP[sampler_name]
    sched_kwargs = OmegaConf.to_container(config["scheduler_kwargs"])
    if sampler_name in ("Flow_Unipc", "Flow_DPM++"):
        sched_kwargs["shift"] = 1
    scheduler = ChosenScheduler(**filter_kwargs(ChosenScheduler, sched_kwargs))

    # Pipeline
    pipeline = WanFunInpaintAudioPipeline(
        transformer=transformer,
        vae=vae,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        scheduler=scheduler,
        clip_image_encoder=clip_image_encoder,
    )

    if ulysses_degree > 1 or ring_degree > 1:
        transformer.enable_multi_gpus_inference()
        if fsdp_dit:
            from functools import partial
            from src.dist import shard_model
            shard_fn = partial(shard_model, device_id=device, param_dtype=torch_dtype)
            pipeline.transformer = shard_fn(pipeline.transformer)

    pipeline.to(device=device)

    if enable_teacache:
        coefficients = get_teacache_coefficients(base_model_path)
        if coefficients is not None:
            print(f"TeaCache enabled (threshold={teacache_threshold}, skip_start={num_skip_start_steps})")
            pipeline.transformer.enable_teacache(
                coefficients, num_inference_steps, teacache_threshold,
                num_skip_start_steps=num_skip_start_steps, offload=False,
            )

    print("All models loaded.")
    return {
        "pipeline": pipeline,
        "audio_encoder": audio_encoder,
        "wav2vec_feature_extractor": wav2vec_feature_extractor,
        "device": device,
        "weight_dtype": torch_dtype,
        "vae": vae,
        "model_dir": model_dir,
        "num_inference_steps": num_inference_steps,
    }


@torch.no_grad()
def generate_video(
    models: dict,
    image_path: str,
    audio_path: str,
    save_path: str,
    *,
    prompt: str = _DEFAULT_PROMPT,
    negative_prompt: str = _DEFAULT_NEGATIVE_PROMPT,
    video_length: int = 81,
    guidance_scale: float = 6.0,
    audio_guidance_scale: float = 3.0,
    audio_scale: float = 1.0,
    neg_scale: float = 1.0,
    neg_steps: int = 0,
    num_inference_steps: int = None,
    seed: int = 43,
    sample_size: list = None,
    fps: int = 25,
    shift: float = 5.0,
    enable_riflex: bool = False,
    riflex_k: int = 6,
    use_dynamic_cfg: bool = False,
    use_dynamic_acfg: bool = False,
    use_un_ip_mask: bool = False,
    cfg_skip_ratio: float = 0.0,
) -> str:
    """Generate an audio-driven portrait video from a reference image.

    Args:
        models:               Bundle returned by ``load_models()``.
        image_path:           Path to reference portrait image (.jpg/.png).
        audio_path:           Path to audio file (wav/mp3/…).
        save_path:            Output .mp4 path.
        prompt:               Text prompt describing the subject.
        negative_prompt:      Negative text prompt.
        video_length:         Maximum number of frames to generate.
        guidance_scale:       Text CFG scale (3–6 recommended).
        audio_guidance_scale: Audio CFG scale (1.8–2 recommended).
        audio_scale:          Audio conditioning strength.
        neg_scale / neg_steps: Negative conditioning parameters.
        num_inference_steps:  Diffusion steps (defaults to value from load_models).
        seed:                 RNG seed.
        sample_size:          [H, W] output resolution. Defaults to [768, 768].
        fps:                  Output frame rate.
        shift:                Flow scheduler shift value.
        enable_riflex:        Enable RIFLEx for long-video temporal attention.
        riflex_k:             RIFLEx frequency index.
        use_dynamic_cfg / use_dynamic_acfg: Dynamic CFG scheduling.
        use_un_ip_mask:       Use unconditional IP mask.
        cfg_skip_ratio:       Skip ratio for CFG computation.

    Returns:
        Absolute path to the saved video (== ``save_path``).
    """
    if sample_size is None:
        sample_size = [768, 768]
    if num_inference_steps is None:
        num_inference_steps = models["num_inference_steps"]

    pipeline = models["pipeline"]
    audio_encoder = models["audio_encoder"]
    wav2vec_feature_extractor = models["wav2vec_feature_extractor"]
    device = models["device"]
    weight_dtype = models["weight_dtype"]
    vae = models["vae"]
    tcr = vae.config.temporal_compression_ratio

    ref_image = Image.open(image_path).convert("RGB")

    # Clamp video_length to audio duration, aligned to VAE temporal stride
    audio_clip = AudioFileClip(audio_path)
    video_length_actual = min(int(audio_clip.duration * fps), video_length)
    if video_length_actual != 1:
        video_length_actual = int((video_length_actual - 1) // tcr * tcr) + 1

    # Audio features
    mel_input, sr = librosa.load(audio_path, sr=16000)
    mel_input = _loudness_norm(mel_input, sr)
    mel_input = mel_input[:int(video_length_actual / fps * sr)]
    print(f"Audio frames: {int(len(mel_input) / sr * fps)}, Video length: {video_length_actual}")

    audio_feature = _get_audio_embed(
        mel_input, wav2vec_feature_extractor, audio_encoder,
        video_length_actual, sr=16000, fps=fps, device="cpu",
    )

    # Build sliding-window context indices (window=5, stride=1)
    indices = (torch.arange(2 * 2 + 1) - 2) * 1
    center = torch.arange(0, video_length_actual).unsqueeze(1) + indices.unsqueeze(0)
    center = torch.clamp(center, min=0, max=audio_feature.shape[0] - 1)
    audio_embeds = audio_feature[center].unsqueeze(0).to(device=device, dtype=weight_dtype)

    sample_h, sample_w = _get_sample_size(ref_image, sample_size)
    latent_frames = (video_length_actual - 1) // tcr + 1

    if enable_riflex:
        pipeline.transformer.enable_riflex(k=riflex_k, L_test=latent_frames)

    input_video, input_video_mask, clip_image = get_image_to_video_latent2(
        ref_image, None, video_length=video_length_actual, sample_size=[sample_h, sample_w]
    )

    generator = torch.Generator(device=device).manual_seed(seed)

    sample = pipeline(
        prompt,
        num_frames=video_length_actual,
        negative_prompt=negative_prompt,
        audio_embeds=audio_embeds,
        audio_scale=audio_scale,
        ip_mask=None,
        use_un_ip_mask=use_un_ip_mask,
        height=sample_h,
        width=sample_w,
        generator=generator,
        neg_scale=neg_scale,
        neg_steps=neg_steps,
        use_dynamic_cfg=use_dynamic_cfg,
        use_dynamic_acfg=use_dynamic_acfg,
        guidance_scale=guidance_scale,
        audio_guidance_scale=audio_guidance_scale,
        num_inference_steps=num_inference_steps,
        video=input_video,
        mask_video=input_video_mask,
        clip_image=clip_image,
        cfg_skip_ratio=cfg_skip_ratio,
        shift=shift,
    ).videos

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        save_videos_grid(sample[:, :, :video_length_actual], tmp_path, fps=fps)
        video_clip = VideoFileClip(tmp_path)
        audio_subclip = audio_clip.subclipped(0, video_length_actual / fps)
        video_clip.with_audio(audio_subclip).write_videofile(
            save_path, codec="libx264", audio_codec="aac", threads=2
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    print(f"Saved to {save_path}")
    return os.path.abspath(save_path)


def generate(args) -> str:
    """Convenience wrapper: load models then generate one video."""
    models = load_models(
        model_dir=args.model_dir,
        config_path=args.config_path,
        weight_dtype=args.weight_dtype,
        sampler_name=args.sampler_name,
        ulysses_degree=args.ulysses_degree,
        ring_degree=args.ring_degree,
        enable_teacache=args.enable_teacache,
        teacache_threshold=args.teacache_threshold,
        num_skip_start_steps=args.num_skip_start_steps,
        num_inference_steps=args.num_inference_steps,
    )
    return generate_video(
        models=models,
        image_path=args.image,
        audio_path=args.audio,
        save_path=args.output,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        video_length=args.video_length,
        guidance_scale=args.guidance_scale,
        audio_guidance_scale=args.audio_guidance_scale,
        audio_scale=args.audio_scale,
        neg_scale=args.neg_scale,
        neg_steps=args.neg_steps,
        num_inference_steps=args.num_inference_steps,
        seed=args.seed,
        sample_size=args.sample_size,
        fps=args.fps,
        shift=args.shift,
        enable_riflex=args.enable_riflex,
        riflex_k=args.riflex_k,
        use_dynamic_cfg=args.use_dynamic_cfg,
        use_dynamic_acfg=args.use_dynamic_acfg,
        cfg_skip_ratio=args.cfg_skip_ratio,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="EchoMimicV3 Flash inference")

    parser.add_argument("--image", type=str, required=True,
                        help="Reference portrait image (.jpg/.png)")
    parser.add_argument("--audio", type=str, required=True,
                        help="Audio file (wav/mp3/…)")
    parser.add_argument("--output", type=str, required=True,
                        help="Output video path (.mp4)")

    parser.add_argument("--model_dir", type=str, default=_DEFAULT_MODEL_DIR,
                        help="Flash model directory")
    parser.add_argument("--config_path", type=str, default=_DEFAULT_CONFIG_PATH,
                        help="Path to config.yaml")
    parser.add_argument("--weight_dtype", type=str, default="bfloat16",
                        choices=["float16", "bfloat16"])
    parser.add_argument("--sampler_name", type=str, default="Flow_Unipc",
                        choices=["Flow", "Flow_Unipc", "Flow_DPM++"])

    parser.add_argument("--prompt", type=str, default=_DEFAULT_PROMPT)
    parser.add_argument("--negative_prompt", type=str, default=_DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--video_length", type=int, default=81)
    parser.add_argument("--guidance_scale", type=float, default=6.0)
    parser.add_argument("--audio_guidance_scale", type=float, default=3.0)
    parser.add_argument("--audio_scale", type=float, default=1.0)
    parser.add_argument("--neg_scale", type=float, default=1.0)
    parser.add_argument("--neg_steps", type=int, default=0)
    parser.add_argument("--num_inference_steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--sample_size", type=int, nargs=2, default=[768, 768],
                        metavar=("H", "W"))
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--shift", type=float, default=5.0)

    parser.add_argument("--enable_teacache", action="store_true", default=True)
    parser.add_argument("--no_teacache", dest="enable_teacache", action="store_false")
    parser.add_argument("--teacache_threshold", type=float, default=0.1)
    parser.add_argument("--num_skip_start_steps", type=int, default=5)

    parser.add_argument("--enable_riflex", action="store_true", default=False)
    parser.add_argument("--riflex_k", type=int, default=6)

    parser.add_argument("--use_dynamic_cfg", action="store_true", default=False)
    parser.add_argument("--use_dynamic_acfg", action="store_true", default=False)
    parser.add_argument("--cfg_skip_ratio", type=float, default=0.0)

    parser.add_argument("--ulysses_degree", type=int, default=1)
    parser.add_argument("--ring_degree", type=int, default=1)

    args = parser.parse_args()
    generate(args)


if __name__ == "__main__":
    main()
