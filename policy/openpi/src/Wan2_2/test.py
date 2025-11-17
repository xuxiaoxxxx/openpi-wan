# import torch
# from PIL import Image
# from diffsynth import save_video
# from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig
# from modelscope import dataset_snapshot_download

# pipe = WanVideoPipeline.from_pretrained(
#     torch_dtype=torch.bfloat16,
#     device="cuda",
#     model_configs=[
#         ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth", offload_device="cpu", path="/mnt/petrelfs/xuxiaoxu/code/DiffSynth-Studio/Wan-AI/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth"),
#         ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="diffusion_pytorch_model*.safetensors", offload_device="cpu",path=["/mnt/petrelfs/xuxiaoxu/code/DiffSynth-Studio/Wan-AI/Wan2.2-TI2V-5B/diffusion_pytorch_model-00001-of-00003.safetensors", "/mnt/petrelfs/xuxiaoxu/code/DiffSynth-Studio/Wan-AI/Wan2.2-TI2V-5B/diffusion_pytorch_model-00002-of-00003.safetensors","/mnt/petrelfs/xuxiaoxu/code/DiffSynth-Studio/Wan-AI/Wan2.2-TI2V-5B/diffusion_pytorch_model-00003-of-00003.safetensors"]),
#         ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth", offload_device="cpu",path="/mnt/petrelfs/xuxiaoxu/code/DiffSynth-Studio/Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"),
#     ],
# )
# print("-"*100)
# print("The pipeline link over....")
# pipe.enable_vram_management()


# print("-"*100)
# print("begin to generate")
# # Text-to-video
# input_image = Image.open("/mnt/petrelfs/xuxiaoxu/code/DiffSynth-Studio/cat_flight.png").resize((1248, 704))

# # video = pipe(
# #     prompt="the Robotic arm stack three cups from left to right",
# #     negative_prompt="do not pick up the cookie box, plate, or any wrong object;  do not pick the wrong bowl or a bowl of other colors, avoid missing the black bowl; do not place the bowl on the table or anywhere other than the plate,  avoid dropping, tilting, or spilling the bowl;  do not show shaking camera or unrealistic robotic motion;  do not include humans, floating objects, or distorted arms;  avoid unrealistic lighting, reflections, or broken geometry; no blur, duplication, or ghosting effects.",
# #     seed=0, tiled=True,
# #     height=704, width=1248,
# #     input_image=input_image,
# #     num_frames=120,
# # )
# video = pipe(
# prompt="两只可爱的橘猫戴上拳击手套，站在一个拳击台上搏斗。",
#     negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
#     seed=0, tiled=True,
#     height=704, width=1248,
#     input_image=input_image,
#     num_frames=121,
# )

# save_video(video, "video7.mp4", fps=15, quality=5)

# # Image-to-video
# dataset_snapshot_download(
#     dataset_id="DiffSynth-Studio/examples_in_diffsynth",
#     local_dir="./",
#     allow_file_pattern=["data/examples/wan/cat_fightning.jpg"]
# )
# input_image = Image.open("data/examples/wan/cat_fightning.jpg").resize((1248, 704))
# video = pipe(
#     prompt="两只可爱的橘猫戴上拳击手套，站在一个拳击台上搏斗。",
#     negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
#     seed=0, tiled=True,
#     height=704, width=1248,
#     input_image=input_image,
#     num_frames=121,
# )
# save_video(video, "video2.mp4", fps=15, quality=5)

model_paths = '''[
    [
        "/mnt/petrelfs/xuxiaoxu/code/DiffSynth-Studio/Wan-AI/Wan2.2-TI2V-5B/diffusion_pytorch_model-00001-of-00003.safetensors",
        "/mnt/petrelfs/xuxiaoxu/code/DiffSynth-Studio/Wan-AI/Wan2.2-TI2V-5B/diffusion_pytorch_model-00002-of-00003.safetensors",
        "/mnt/petrelfs/xuxiaoxu/code/DiffSynth-Studio/Wan-AI/Wan2.2-TI2V-5B/diffusion_pytorch_model-00003-of-00003.safetensors"
    ],
    "/mnt/petrelfs/xuxiaoxu/code/DiffSynth-Studio/Wan-AI/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth",
    "/mnt/petrelfs/xuxiaoxu/code/DiffSynth-Studio/Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"
]'''

import json
data = json.loads(model_paths)
import pdb; pdb.set_trace()