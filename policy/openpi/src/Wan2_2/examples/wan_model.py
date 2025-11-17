import torch, os, json
import sys
sys.path.append('/mnt/petrelfs/xuxiaoxu/code/base_openpi/RoboTwin/policy/openpi/src/Wan2_2')
from diffsynth import load_state_dict
from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig
from diffsynth.trainers.utils import DiffusionTrainingModule, ModelLogger, launch_training_task, wan_parser
from diffsynth.trainers.unified_dataset import UnifiedDataset, LoadVideo, LoadAudio, ImageCropAndResize, ToAbsolutePath
os.environ["TOKENIZERS_PARALLELISM"] = "false"


class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None, audio_processor_config=None,
        trainable_models='dit',
        lora_base_model=None, lora_target_modules="q,k,v,o,ffn.0,ffn.2", lora_rank=32, lora_checkpoint=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs='input_image',
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        cotrain_M1=False,
        is_action=False,
        device=None
    ):
        super().__init__()
        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, enable_fp8_training=False)
        self.pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, cotrain_M1=cotrain_M1, is_action=is_action)
        
        # self.pipe.load_lora(self.pipe.dit, "/mnt/petrelfs/xuxiaoxu/code/InternVLA-M1/results/Checkpoints/Wan_Lora_libero_goal/main/Img_81/Wan_Lora_libero_goal_main_Img_81/checkpoints/steps_50000_pytorch_model.pt", alpha=1)
        # import pdb; pdb.set_trace()
        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint=lora_checkpoint,
            enable_fp8_training=False,
        )
        
        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs if extra_inputs is not None else []
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        
        
    def forward_preprocess(self, data):
        # import pdb; pdb.set_trace()
        # CFG-sensitive parameters
        inputs_posi = {"prompt": data["action_condition"]}
        inputs_nega = {}
        # data: frames of video
        # CFG-unsensitive parameters
        inputs_shared = {
            # Assume you are using this pipeline for inference,
            # please fill in the input parameters.
            "input_video": data["video"],
            "height": data["video"][0].shape[1],
            "width": data["video"][0].shape[0],
            "num_frames": len(data["video"]),
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        
        # Extra inputs
        for extra_input in self.extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][0]

        
        # Pipeline units will automatically process the input parameters.
        for unit in self.pipe.units:
            inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(unit, self.pipe, inputs_shared, inputs_posi, inputs_nega)
        return {**inputs_shared, **inputs_posi}
    
    
    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.forward_preprocess(data)
        # import pdb; pdb.set_trace()
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        loss = self.pipe.training_loss(**models, **inputs)
        return loss
    
    def forward_temporal(self, data, inputs=None):
        if inputs is None: inputs = self.forward_preprocess(data)
        # import pdb; pdb.set_trace()
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        temporal = self.pipe.temporal_compute(**models, **inputs)
        return temporal


def get_wan2_2_interface(cotrain_M1=False, lora=False, is_action=False, freeze=False, device=None):
    '''
    when cotrain ---> cotrain with M1, the text embeddings is the inputs of VLMs
    lora ----> set the Wan lora setting
    is_action ---> use the action as text input instead of text
    baseline --> trainable_models is 'dit', others keep normal
    '''

    parser = wan_parser()
    args, unknown = parser.parse_known_args()
    trainable_models = args.trainable_models
    lora_base_model = None
    if freeze:
        trainable_models = ''
    else:
        trainable_models = 'dit'
    
    if lora:
        trainable_models = None
        lora_base_model = 'dit'
        lora_target_modules = "q,k,v,o,ffn.0,ffn.2"
        lora_rank = 32

    model = WanTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        audio_processor_config=args.audio_processor_config,
        trainable_models=trainable_models,
        lora_base_model=lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        cotrain_M1=cotrain_M1,
        is_action=is_action,
        device=device
    )
    # import pdb; pdb.set_trace()
    # if pretrained:
    #     for param in model.parameters():
    #         param.requires_grad = False
    # # import pdb; pdb.set_trace()
    return model



if __name__ == "__main__":
    wan2_2 = get_wan2_2_interface()
    H = W = 224
    videos = [torch.rand(H, W) for _ in range(2)]
    action_condition = [torch.rand(64, 128) for _ in range(2)]
    loss = wan2_2({"video": videos, "action_condition":action_condition})
    import pdb; pdb.set_trace()