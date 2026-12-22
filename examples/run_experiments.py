# this code runs the experiments for the plenoptic gaussian splatting paper

import os
from typing import List
import yaml
import argparse

SIMPLE_TRAINER_PATH = os.path.join(os.path.dirname(__file__), "simple_trainer.py")
class experiment:
    """ this class defines the experiment object, which containes all the parameters for the gaussian splatting experiments."""
    def __init__(self, 
                 name : str,
                 strategy : str,
                 data_dir : str,
                 result_dir : str,
                 test_every : int = None,
                 normalize_world : bool = None,
                 camera_model : str = None,
                 batch_size : int = None,
                 max_steps : int = None,
                 eval_steps : List[int] = None,
                 save_steps : List[int] = None,
                 save_ply : bool = None,
                 ply_steps : List[int] = None,
                 # added parameters
                 depth_loss : bool = None,
                 depth_lambda : float = None,
                 lens_ray : int = None,
                 disparity_max : float = None,
                 pitch : bool = None,
                 images_to_exclude : List[str] = None,
                 backend : str = None,
                 tile_size : int = None,
                 scale_reg : float = None,
                 max_scale_reg : float = None,
                 max_scale_threshold : float = None,
                 anisotropy_reg : float = None,
                 max_anisotropy_ratio : float = None,
                 # strategies_parameters
                 absgrad : bool = None,
                 grow_grad2d : float = None,
                 grow_scale2d : float = None,
                 prune_scale2d : float = None,
                 grow_scale3d : float = None,
                 prune_scale3d : float = None,
                 reset_every : int = None,
                 refine_every : int = None,
                 pause_refine_after_reset : int = None,):
        
        
        self.name = name
        self.strategy = strategy
        self.data_dir = data_dir
        self.result_dir = result_dir
        self.test_every = test_every
        self.normalize_world = normalize_world
        self.camera_model = camera_model
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.eval_steps = eval_steps
        self.save_steps = save_steps
        self.save_ply = save_ply
        self.ply_steps = ply_steps
        # added parameters
        self.depth_loss = depth_loss
        self.depth_lambda = depth_lambda
        self.lens_ray = lens_ray
        self.lens_per_gaussian = 3*lens_ray*(lens_ray-1)+1
        self.disparity_max = disparity_max
        self.pitch = pitch
        self.images_to_exclude = images_to_exclude
        self.backend = backend
        self.tile_size = tile_size
        self.scale_reg = scale_reg
        self.max_scale_reg = max_scale_reg
        self.max_scale_threshold = max_scale_threshold
        self.anisotropy_reg = anisotropy_reg
        self.max_anisotropy_ratio = max_anisotropy_ratio
        # strategies_parameters
        self.absgrad = absgrad
        self.grow_grad2d = grow_grad2d
        self.grow_scale2d = grow_scale2d
        self.prune_scale2d = prune_scale2d
        self.grow_scale3d = grow_scale3d
        self.prune_scale3d = prune_scale3d
        self.reset_every = reset_every
        self.refine_every = refine_every
        self.pause_refine_after_reset = pause_refine_after_reset
    @classmethod
    def load_from_cfg(cls, cfg_path : str):
        with open(cfg_path, 'r') as f:
            cfg = yaml.safe_load(f)

        # Track missing parameters
        missing_params = []
        required_params = ["name", "strategy", "data_dir", "result_dir"]
        
        # Check required parameters
        for param in required_params:
            if param not in cfg:
                raise ValueError(f"Required parameter '{param}' missing from config file: {cfg_path}")
        
        # Extract strategy params
        strategy_cfg = cfg.get("strategy", {})
        
        # Helper to track and notify missing params
        def get_param(key, cfg_dict=cfg):
            if key not in cfg_dict:
                missing_params.append(key)
                return None
            return cfg_dict[key]
        
        def get_strategy_param(key):
            if key not in strategy_cfg:
                missing_params.append(f"strategy.{key}")
                return None
            return strategy_cfg[key]

        params = {
            "name": cfg["name"],
            "strategy": cfg["strategy"]["type"],
            "data_dir": cfg["data_dir"],
            "result_dir": cfg["result_dir"],
            "test_every": get_param("test_every"),
            "normalize_world": get_param("normalize_world_space"),
            "camera_model": get_param("camera_model"),
            "batch_size": get_param("batch_size"),
            "max_steps": get_param("max_steps"),
            "eval_steps": get_param("eval_steps"),
            "save_steps": get_param("save_steps"),
            "save_ply": get_param("save_ply"),
            "ply_steps": get_param("ply_steps"),
            "depth_loss": get_param("depth_loss"),
            "depth_lambda": get_param("depth_lambda"),
            "lens_ray": get_param("lens_ray"),
            "disparity_max": get_param("disparity_max"),
            "pitch": get_param("pitch"),
            "images_to_exclude": get_param("images_to_exclude"),
            "backend": get_param("backend"),
            "tile_size": get_param("tile_size"),
            "scale_reg": get_param("scale_reg"),
            "max_scale_reg": get_param("max_scale_reg"),
            "max_scale_threshold": get_param("max_scale_threshold"),
            "anisotropy_reg": get_param("anisotropy_reg"),
            "max_anisotropy_ratio": get_param("max_anisotropy_ratio"),
            "absgrad": get_strategy_param("absgrad"),
            "grow_grad2d": get_strategy_param("grow_grad2d"),
            "grow_scale2d": get_strategy_param("grow_scale2d"),
            "grow_scale3d": get_strategy_param("grow_scale3d"),
            "prune_scale2d": get_strategy_param("prune_scale2d"),
            "prune_scale3d": get_strategy_param("prune_scale3d"),
            "reset_every": get_strategy_param("reset_every"),
            "refine_every": get_strategy_param("refine_every"),
            "pause_refine_after_reset": get_strategy_param("pause_refine_after_reset"),
        }
        
        # Notify about missing parameters
        if missing_params:
            print(f"\n⚠️  WARNING: Missing parameters in config file {cfg_path}:")
            for param in missing_params:
                print(f"   - {param}")
            print(f"These parameters will use program defaults.\n")

        return cls(**params)

    def __str__(self):
        return f"Experiment {self.name} with strategy {self.strategy} and data {self.data_dir}"
    
    def run(self):
        """ this function runs the experiment using the simple trainer. """
        command = f"python {SIMPLE_TRAINER_PATH} "
        command += f"{self.strategy} "
        command += f"--data_dir {self.data_dir} "
        command += f"--result_dir {self.result_dir} "
        
        # Add optional parameters only if they are provided (not None)
        if self.test_every is not None:
            command += f"--test_every {self.test_every} "
        if self.normalize_world is not None:
            command += "--normalize_world_space " if self.normalize_world else "--no-normalize_world_space "
        if self.camera_model is not None:
            command += f"--camera_model {self.camera_model} "
        if self.batch_size is not None:
            command += f"--batch_size {self.batch_size} "
        if self.max_steps is not None:
            command += f"--max_steps {self.max_steps} "
        if self.eval_steps is not None:
            command += f"--eval_steps {' '.join(map(str, self.eval_steps))} "
        if self.save_steps is not None:
            command += f"--save_steps {' '.join(map(str, self.save_steps))} "
        if self.save_ply is not None:
            command += "--save-ply " if self.save_ply else "--no-save-ply "
        if self.ply_steps is not None:
            command += f"--ply_steps {' '.join(map(str, self.ply_steps))} "
        if self.depth_loss is not None:
            command += "--depth-loss " if self.depth_loss else "--no-depth-loss "
        if self.depth_lambda is not None:
            command += f"--depth_lambda {self.depth_lambda} "
        if self.lens_ray is not None:
            command += f"--lens_ray {self.lens_ray} "
        if self.lens_per_gaussian is not None:
            command += f"--lens_per_gaussian {self.lens_per_gaussian} "
        if self.disparity_max is not None:
            command += f"--disparity_max {self.disparity_max} "
        if self.pitch is not None:
            command += "--pitch " if self.pitch else "--no-pitch "
        if self.images_to_exclude is not None:
            command += f"--images_to_exclude {' '.join(self.images_to_exclude)} "
        if self.backend is not None:
            command += f"--backend {self.backend} "
        if self.tile_size is not None:
            command += f"--tile_size {self.tile_size} "
        if self.scale_reg is not None:
            command += f"--scale_reg {self.scale_reg} "
        if self.max_scale_reg is not None:
            command += f"--max_scale_reg {self.max_scale_reg} "
        if self.max_scale_threshold is not None:
            command += f"--max_scale_threshold {self.max_scale_threshold} "
        if self.anisotropy_reg is not None:
            command += f"--anisotropy_reg {self.anisotropy_reg} "
        if self.max_anisotropy_ratio is not None:
            command += f"--max_anisotropy_ratio {self.max_anisotropy_ratio} "
        # strategies_parameters
        if self.absgrad is not None:
            command += " --strategy.absgrad " if self.absgrad else " --strategy.no-absgrad "
        if self.grow_grad2d is not None:
            command += f"--strategy.grow_grad2d {self.grow_grad2d} "
        if self.grow_scale2d is not None:
            command += f"--strategy.grow_scale2d {self.grow_scale2d} "
        if self.grow_scale3d is not None:
            command += f"--strategy.grow_scale3d {self.grow_scale3d} "
        if self.prune_scale3d is not None:
            command += f"--strategy.prune_scale3d {self.prune_scale3d} "
        if self.prune_scale2d is not None:
            command += f"--strategy.prune_scale2d {self.prune_scale2d} "
        if self.reset_every is not None:
            command += f"--strategy.reset_every {self.reset_every} "
        if self.refine_every is not None:
            command += f"--strategy.refine_every {self.refine_every} "
        if self.pause_refine_after_reset is not None:
            command += f"--strategy.pause_refine_after_reset {self.pause_refine_after_reset} "
        
        print(f"Running experiment: {self.name}")
        print(f"Command: {command}")
        try:
            os.system(command)
        except Exception as e:
            print(f"Error running experiment {self.name}: {e}")
    

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Run gaussian splatting experiments")
    parser.add_argument("--cfg", type=str, help="Path to a single config file")
    parser.add_argument("--cfg_dir", type=str, help="Path to a directory containing config files")
    args = parser.parse_args()

    experiments = []

    if args.cfg:
        experiments.append(experiment.load_from_cfg(args.cfg))
    elif args.cfg_dir:
        cfg_files = [f for f in os.listdir(args.cfg_dir) if f.endswith('.yaml')]
        experiments = [experiment.load_from_cfg(os.path.join(args.cfg_dir, cfg)) for cfg in sorted(cfg_files)]
    else:
        print("Please provide either --cfg or --cfg_dir")
        exit(1)

    for exp in experiments:
        exp.run()
    