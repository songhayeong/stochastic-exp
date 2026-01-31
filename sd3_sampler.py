from typing import List, Tuple, Optional
import math
import torch

from tqdm import tqdm
from diffusers import StableDiffusion3Pipeline


# =======================================================================
# Factory
# =======================================================================

__SOLVER__ = {}

def register_solver(name:str):
    def wrapper(cls):
        if __SOLVER__.get(name, None) is not None:
            raise ValueError(f"Solver {name} already registered.")
        __SOLVER__[name] = cls
        return cls
    return wrapper

def get_solver(name:str, **kwargs):
    if name not in __SOLVER__:
        raise ValueError(f"Solver {name} does not exist.")
    return __SOLVER__[name](**kwargs)

# =======================================================================


class StableDiffusion3Base():
    def __init__(self, model_key:str='stabilityai/stable-diffusion-3-medium-diffusers', device='cuda', dtype=torch.float16):
        self.device = device
        self.dtype = dtype

        pipe = StableDiffusion3Pipeline.from_pretrained(model_key, torch_dtype=self.dtype)

        self.scheduler = pipe.scheduler

        self.tokenizer_1 = pipe.tokenizer
        self.tokenizer_2 = pipe.tokenizer_2
        self.tokenizer_3 = pipe.tokenizer_3
        self.text_enc_1 = pipe.text_encoder
        self.text_enc_2 = pipe.text_encoder_2
        self.text_enc_3 = pipe.text_encoder_3

        self.vae=pipe.vae
        self.transformer = pipe.transformer
        self.transformer.eval()
        self.transformer.requires_grad_(False)

        self.vae_scale_factor = (
            2 ** (len(self.vae.config.block_out_channels)-1) if hasattr(self, "vae") and self.vae is not None else 8
        )

        del pipe

    def encode_prompt(self, prompt: List[str], batch_size:int=1) -> List[torch.Tensor]:
        '''
        We assume that
        1. number of tokens < max_length
        2. one prompt for one image
        '''
        # CLIP encode (used for modulation of adaLN-zero)
        # now, we have two CLIPs
        text_clip1_ids = self.tokenizer_1(prompt,
                                          padding="max_length",
                                          max_length=77,
                                          truncation=True,
                                          return_tensors='pt').input_ids
        text_clip1_emb = self.text_enc_1(text_clip1_ids.to(self.text_enc_1.device), output_hidden_states=True)
        pool_clip1_emb = text_clip1_emb[0].to(dtype=self.dtype, device=self.text_enc_1.device)
        text_clip1_emb = text_clip1_emb.hidden_states[-2].to(dtype=self.dtype, device=self.text_enc_1.device)

        text_clip2_ids = self.tokenizer_2(prompt,
                                          padding="max_length",
                                          max_length=77,
                                          truncation=True,
                                          return_tensors='pt').input_ids
        text_clip2_emb = self.text_enc_2(text_clip2_ids.to(self.text_enc_2.device), output_hidden_states=True)
        pool_clip2_emb = text_clip2_emb[0].to(dtype=self.dtype, device=self.text_enc_2.device)
        text_clip2_emb = text_clip2_emb.hidden_states[-2].to(dtype=self.dtype, device=self.text_enc_2.device)

        # T5 encode (used for text condition)
        text_t5_ids = self.tokenizer_3(prompt,
                                       padding="max_length",
                                       max_length=77,
                                       truncation=True,
                                       add_special_tokens=True,
                                       return_tensors='pt').input_ids
        text_t5_emb = self.text_enc_3(text_t5_ids.to(self.text_enc_3.device))[0]
        text_t5_emb = text_t5_emb.to(dtype=self.dtype, device=self.text_enc_3.device)


        # Merge
        clip_prompt_emb = torch.cat([text_clip1_emb, text_clip2_emb], dim=-1)
        clip_prompt_emb = torch.nn.functional.pad(
            clip_prompt_emb, (0, text_t5_emb.shape[-1] - clip_prompt_emb.shape[-1])
        )
        prompt_emb = torch.cat([clip_prompt_emb, text_t5_emb], dim=-2)
        pooled_prompt_emb = torch.cat([pool_clip1_emb, pool_clip2_emb], dim=-1)

        return prompt_emb, pooled_prompt_emb


    def initialize_latent(self, img_size:Tuple[int], batch_size:int=1, **kwargs):
        H, W = img_size
        lH, lW = H//self.vae_scale_factor, W//self.vae_scale_factor
        lC = self.transformer.config.in_channels
        latent_shape = (batch_size, lC, lH, lW)

        z = torch.randn(latent_shape, device=self.device, dtype=self.dtype)

        return z

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        z = self.vae.encode(image).latent_dist.sample()
        z = (z-self.vae.config.shift_factor) * self.vae.config.scaling_factor
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = (z/self.vae.config.scaling_factor) + self.vae.config.shift_factor
        return self.vae.decode(z, return_dict=False)[0]

    def predict_vector(self, z, t, prompt_emb, pooled_emb):
        v = self.transformer(hidden_states=z,
                             timestep=t,
                             pooled_projections=pooled_emb,
                             encoder_hidden_states=prompt_emb,
                             return_dict=False)[0]
        return v

class SD3Euler(StableDiffusion3Base):
    def __init__(self, model_key:str='stabilityai/stable-diffusion-3-medium-diffusers', device='cuda'):
        super().__init__(model_key=model_key, device=device)

    def inversion(self, src_img, prompts: List[str], NFE:int, cfg_scale: float=1.0, batch_size: int=1,
                  prompt_emb:Optional[List[torch.Tensor]]=None,
                  null_emb:Optional[List[torch.Tensor]]=None):

        # encode text prompts
        with torch.no_grad():
            if prompt_emb is None or prompt_emb[0] is None:
                prompt_emb, pooled_emb = self.encode_prompt(prompts, batch_size)
            else:
                prompt_emb, pooled_emb = prompt_emb[0], prompt_emb[1]

            prompt_emb = prompt_emb.to(self.transformer.device)
            pooled_emb = pooled_emb.to(self.transformer.device)

            if null_emb is None:
                null_prompt_emb, null_pooled_emb = self.encode_prompt([""])
            else:
                null_prompt_emb, null_pooled_emb = null_emb[0], null_emb[1]

            null_prompt_emb = null_prompt_emb.to(self.transformer.device)
            null_pooled_emb = null_pooled_emb.to(self.transformer.device)

        # initialize latent
        src_img = src_img.to(device=self.vae.device, dtype=self.dtype)
        with torch.no_grad():
            z = self.encode(src_img).to(self.transformer.device)

        # timesteps (default option. You can make your custom here.)
        self.scheduler.set_timesteps(NFE, device=self.transformer.device)
        timesteps = self.scheduler.timesteps
        timesteps = torch.cat([timesteps, torch.zeros(1, device=self.transformer.device)])
        timesteps = reversed(timesteps)
        sigmas = timesteps / self.scheduler.config.num_train_timesteps

        # Solve ODE
        pbar = tqdm(timesteps[:-1], total=NFE, desc='SD3 Euler Inversion')
        for i, t in enumerate(pbar):
            timestep = t.expand(z.shape[0]).to(self.transformer.device)
            with torch.no_grad():
                pred_v = self.predict_vector(z, timestep, prompt_emb, pooled_emb)
                if cfg_scale != 1.0:
                    pred_null_v = self.predict_vector(z, timestep, null_prompt_emb, null_pooled_emb)
                else:
                    pred_null_v = 0.0

            sigma = sigmas[i]
            sigma_next = sigmas[i+1]

            z = z + (sigma_next - sigma) * (pred_null_v + cfg_scale * (pred_v - pred_null_v))

        return z

    def sample(self, prompts: List[str], NFE:int, img_shape: Optional[Tuple[int]]=None,
               cfg_scale: float=1.0, batch_size: int = 1,
               latent:Optional[List[torch.Tensor]]=None,
               prompt_emb:Optional[List[torch.Tensor]]=None,
               null_emb:Optional[List[torch.Tensor]]=None):

        imgH, imgW = img_shape if img_shape is not None else (1024, 1024)

        def _dc_residual(x0t: torch.Tensor) -> torch.Tensor:
            if "sr" in task:
                return operator.A_pinv(measurement) - operator.A_pinv(operator.A(x0t))
            return operator.At(measurement) - operator.At(operator.A(x0t))

        def _dc_loss_from_z(z_latent: torch.Tensor) -> torch.Tensor:
            x0t = self.decode(z_latent).float()
            residual = _dc_residual(x0t)
            return 0.5 * torch.sum(residual.view(1, -1) ** 2)

        def _meas_loss_from_z(z_latent: torch.Tensor) -> torch.Tensor:
            x0t = self.decode(z_latent).float()
            residual = operator.A(x0t) - measurement
            return 0.5 * torch.sum(residual.view(1, -1) ** 2)

        # encode text prompts
        with torch.no_grad():
            if prompt_emb is None:
                prompt_emb, pooled_emb = self.encode_prompt(prompts, batch_size)
            else:
                prompt_emb, pooled_emb = prompt_emb[0], prompt_emb[1]

            prompt_emb = prompt_emb.to(self.transformer.device)
            pooled_emb = pooled_emb.to(self.transformer.device)

            if null_emb is None or null_emb[0] is None:
                null_prompt_emb, null_pooled_emb = self.encode_prompt([""], batch_size)
            else:
                null_prompt_emb, null_pooled_emb = null_emb[0], null_emb[1]

            null_prompt_emb = null_prompt_emb.to(self.transformer.device)
            null_pooled_emb = null_pooled_emb.to(self.transformer.device)

        # initialize latent
        if latent is None:
            z = self.initialize_latent((imgH, imgW), batch_size)
        else:
            z = latent

        # timesteps (default option. You can make your custom here.)
        self.scheduler.set_timesteps(NFE, device=self.device)
        timesteps = self.scheduler.timesteps
        sigmas = timesteps / self.scheduler.config.num_train_timesteps

        # Solve ODE
        pbar = tqdm(timesteps, total=NFE, desc='SD3 Euler')
        for i, t in enumerate(pbar):
            timestep = t.expand(z.shape[0]).to(self.device)
            pred_v = self.predict_vector(z, timestep, prompt_emb, pooled_emb)
            if cfg_scale != 1.0:
                pred_null_v = self.predict_vector(z, timestep, null_prompt_emb, null_pooled_emb)
            else:
                pred_null_v = 0.0

            sigma = sigmas[i]
            sigma_next = sigmas[i+1] if i+1 < NFE else 0.0

            z = z + (sigma_next - sigma) * (pred_null_v + cfg_scale * (pred_v - pred_null_v))

        # decode
        with torch.no_grad():
            img = self.decode(z)
        return img

@register_solver("flowdps")
class SD3FlowDPS(SD3Euler):
    def data_consistency(self, z0t, operator, measurement, task, stepsize:int=30.0):
        z0t = z0t.requires_grad_(True)
        num_iters = 3
        for _ in range(num_iters):
            x0t = self.decode(z0t).float()
            if "sr" in task:
                loss = torch.linalg.norm((operator.A_pinv(measurement) - operator.A_pinv(operator.A(x0t))).view(1, -1))
            else:
                loss = torch.linalg.norm((operator.At(measurement) - operator.At(operator.A(x0t))).view(1, -1))
            grad = torch.autograd.grad(loss, z0t)[0].half()
            z0t = z0t - stepsize*grad

        return z0t.detach()

    def sample(self, measurement, operator, task,
               prompts: List[str], NFE:int,
               img_shape: Optional[Tuple[int]]=None,
               cfg_scale: float=1.0, batch_size: int = 1,
               step_size: float=30.0,
               langevin_lik_weight: float = 0.0,
               langevin_steps: int = 0,
               langevin_step_size: float = 0.0,
               langevin_noise_scale: float = 1.0,
               langevin_pos: str = "after_dc",
               langevin_lik_loss: str = "normal",
               debug_noise: bool = False,
               latent:Optional[List[torch.Tensor]]=None,
               prompt_emb:Optional[List[torch.Tensor]]=None,
               null_emb:Optional[List[torch.Tensor]]=None):

        imgH, imgW = img_shape if img_shape is not None else (1024, 1024)

        def _dc_residual(x0t: torch.Tensor) -> torch.Tensor:
            if "sr" in task:
                return operator.A_pinv(measurement) - operator.A_pinv(operator.A(x0t))
            return operator.At(measurement) - operator.At(operator.A(x0t))

        def _dc_loss_from_z(z_latent: torch.Tensor) -> torch.Tensor:
            x0t = self.decode(z_latent).float()
            residual = _dc_residual(x0t)
            return 0.5 * torch.sum(residual.view(1, -1) ** 2)

        def _meas_loss_from_z(z_latent: torch.Tensor) -> torch.Tensor:
            x0t = self.decode(z_latent).float()
            residual = operator.A(x0t) - measurement
            return 0.5 * torch.sum(residual.view(1, -1) ** 2)

        # encode text prompts
        with torch.no_grad():
            if prompt_emb is None or prompt_emb[0] is None:
                prompt_emb, pooled_emb = self.encode_prompt(prompts, batch_size)
            else:
                prompt_emb, pooled_emb = prompt_emb[0], prompt_emb[1]

            prompt_emb = prompt_emb.to(self.transformer.device)
            pooled_emb = pooled_emb.to(self.transformer.device)

            if null_emb is None or null_emb[0] is None:
                null_prompt_emb, null_pooled_emb = self.encode_prompt([""], batch_size)
            else:
                null_prompt_emb, null_pooled_emb = null_emb[0], null_emb[1]

            null_prompt_emb = null_prompt_emb.to(self.transformer.device)
            null_pooled_emb = null_pooled_emb.to(self.transformer.device)

        # initialize latent
        if latent is None:
            z = self.initialize_latent((imgH, imgW), batch_size)
        else:
            z = latent

        # timesteps (default option. You can make your custom here.)
        self.scheduler.config.shift = 4.0
        self.scheduler.set_timesteps(NFE, device=self.device)
        timesteps = self.scheduler.timesteps
        sigmas = timesteps / self.scheduler.config.num_train_timesteps

        # Solve ODE
        pbar = tqdm(timesteps, total=NFE, desc='SD3-FlowDPS')
        for i, t in enumerate(pbar):
            timestep = t.expand(z.shape[0]).to(self.device)

            with torch.no_grad():
                pred_v = self.predict_vector(z, timestep, prompt_emb, pooled_emb)
                if cfg_scale != 1.0:
                    pred_null_v = self.predict_vector(z, timestep, null_prompt_emb, null_pooled_emb)
                else:
                    pred_null_v = 0.0

            sigma = sigmas[i]
            sigma_next = sigmas[i+1] if i+1 < NFE else 0.0

            # denoising
            z0t = z - sigma * (pred_null_v + cfg_scale * (pred_v-pred_null_v))
            z1t = z + (1-sigma) * (pred_null_v + cfg_scale * (pred_v-pred_null_v))
            delta = sigma - sigma_next

            if langevin_steps > 0 and langevin_step_size > 0.0 and langevin_pos == "before_dc":
                if debug_noise:
                    z_before = z0t.detach()
                    if hasattr(operator, "A"):
                        dc_loss_before = _dc_loss_from_z(z_before).detach()
                        meas_loss_before = _meas_loss_from_z(z_before).detach()
                z_l = z0t
                for _ in range(langevin_steps):
                    with torch.no_grad():
                        pred_v_l = self.predict_vector(z_l, timestep, prompt_emb, pooled_emb)
                        if cfg_scale != 1.0:
                            pred_null_v_l = self.predict_vector(z_l, timestep, null_prompt_emb, null_pooled_emb)
                        else:
                            pred_null_v_l = 0.0
                        v_cfg = pred_null_v_l + cfg_scale * (pred_v_l - pred_null_v_l)
                        drift = -v_cfg
                    if langevin_lik_weight > 0.0:
                        z_l_req = z_l.detach().requires_grad_(True)
                        if langevin_lik_loss == "meas":
                            dc_loss = _meas_loss_from_z(z_l_req)
                        else:
                            dc_loss = _dc_loss_from_z(z_l_req)
                        grad = torch.autograd.grad(dc_loss, z_l_req)[0].to(dtype=z_l.dtype)
                        drift = drift - langevin_lik_weight * grad
                    with torch.no_grad():
                        eps = torch.randn_like(z_l)
                        z_l = z_l + langevin_step_size * drift + math.sqrt(2 * langevin_step_size) * eps * langevin_noise_scale
                z0t = z_l
                if debug_noise:
                    z_after = z0t
                    delta_norm = torch.linalg.norm((z_after - z_before).view(1, -1))
                    print(f"[debug] Langevin (before_dc) ||z_after - z_before||: {delta_norm.item():.6f}")
                    if hasattr(operator, "A"):
                        dc_loss_after = _dc_loss_from_z(z_after).detach()
                        meas_loss_after = _meas_loss_from_z(z_after).detach()
                        print(f"[debug] Langevin (before_dc) dc_loss: {dc_loss_before.item():.6f} -> {dc_loss_after.item():.6f}")
                        print(f"[debug] Langevin (before_dc) meas_loss: {meas_loss_before.item():.6f} -> {meas_loss_after.item():.6f}")
                    if not torch.isfinite(z_after).all():
                        raise ValueError("[debug] Non-finite z after Langevin (before_dc).")
                    if hasattr(operator, "A"):
                        with torch.no_grad():
                            x_before = self.decode(z_before).float()
                            x_after = self.decode(z_after).float()
                            y_before = operator.A(x_before)
                            y_after = operator.A(x_after)
                            res_before = torch.linalg.norm((y_before - measurement).view(1, -1))
                            res_after = torch.linalg.norm((y_after - measurement).view(1, -1))
                        print(f"[debug] Langevin (before_dc) residuals: {res_before.item():.6f} -> {res_after.item():.6f}")
                        if res_after > 10.0 * (res_before + 1e-12):
                            print("[debug] Warning: Langevin residual exploded (before_dc).")

            if i < NFE:
                z0y = self.data_consistency(z0t, operator, measurement, task=task, stepsize=step_size)
                z0y = (1-sigma) * z0t + sigma * z0y

            if langevin_steps > 0 and langevin_step_size > 0.0 and langevin_pos == "after_dc":
                if debug_noise:
                    z_before = z0y.detach()
                    if hasattr(operator, "A"):
                        dc_loss_before = _dc_loss_from_z(z_before).detach()
                        meas_loss_before = _meas_loss_from_z(z_before).detach()
                z_l = z0y
                for _ in range(langevin_steps):
                    with torch.no_grad():
                        pred_v_l = self.predict_vector(z_l, timestep, prompt_emb, pooled_emb)
                        if cfg_scale != 1.0:
                            pred_null_v_l = self.predict_vector(z_l, timestep, null_prompt_emb, null_pooled_emb)
                        else:
                            pred_null_v_l = 0.0
                        v_cfg = pred_null_v_l + cfg_scale * (pred_v_l - pred_null_v_l)
                        drift = -v_cfg
                    if langevin_lik_weight > 0.0:
                        z_l_req = z_l.detach().requires_grad_(True)
                        if langevin_lik_loss == "meas":
                            dc_loss = _meas_loss_from_z(z_l_req)
                        else:
                            dc_loss = _dc_loss_from_z(z_l_req)
                        grad = torch.autograd.grad(dc_loss, z_l_req)[0].to(dtype=z_l.dtype)
                        drift = drift - langevin_lik_weight * grad
                    with torch.no_grad():
                        eps = torch.randn_like(z_l)
                        z_l = z_l + langevin_step_size * drift + math.sqrt(2 * langevin_step_size) * eps * langevin_noise_scale
                z0y = z_l
                if debug_noise:
                    z_after = z0y
                    delta_norm = torch.linalg.norm((z_after - z_before).view(1, -1))
                    print(f"[debug] Langevin (after_dc) ||z_after - z_before||: {delta_norm.item():.6f}")
                    if hasattr(operator, "A"):
                        dc_loss_after = _dc_loss_from_z(z_after).detach()
                        meas_loss_after = _meas_loss_from_z(z_after).detach()
                        print(f"[debug] Langevin (after_dc) dc_loss: {dc_loss_before.item():.6f} -> {dc_loss_after.item():.6f}")
                        print(f"[debug] Langevin (after_dc) meas_loss: {meas_loss_before.item():.6f} -> {meas_loss_after.item():.6f}")
                    if not torch.isfinite(z_after).all():
                        raise ValueError("[debug] Non-finite z after Langevin (after_dc).")
                    if hasattr(operator, "A"):
                        with torch.no_grad():
                            x_before = self.decode(z_before).float()
                            x_after = self.decode(z_after).float()
                            y_before = operator.A(x_before)
                            y_after = operator.A(x_after)
                            res_before = torch.linalg.norm((y_before - measurement).view(1, -1))
                            res_after = torch.linalg.norm((y_after - measurement).view(1, -1))
                        print(f"[debug] Langevin (after_dc) residuals: {res_before.item():.6f} -> {res_after.item():.6f}")
                        if res_after > 10.0 * (res_before + 1e-12):
                            print("[debug] Warning: Langevin residual exploded (after_dc).")

            # renoising
            noise = math.sqrt(sigma_next) * z1t + math.sqrt(1-sigma_next) * torch.randn_like(z1t)
            z = z0y + (sigma-delta) * (noise - z0y)

        # decode
        with torch.no_grad():
            img = self.decode(z)
        return img

@register_solver("flowchef")
class SD3FlowChef(SD3Euler):
    def data_consistency(self, z0t, operator, measurement, task):
        z0t = z0t.requires_grad_(True)
        x0t = self.decode(z0t).float()
        if "sr" in task:
            loss = torch.linalg.norm((operator.A_pinv(measurement) - operator.A_pinv(operator.A(x0t))).view(1, -1))
        else:
            loss = torch.linalg.norm((operator.At(measurement) - operator.At(operator.A(x0t))).view(1, -1))
        grad = torch.autograd.grad(loss, z0t)[0].half()
        return grad.detach()


    def sample(self, measurement, operator, task,
               prompts: List[str], NFE:int,
               img_shape: Optional[Tuple[int]]=None,
               cfg_scale: float=1.0, batch_size: int = 1,
               step_size: float=50.0,
               latent:Optional[List[torch.Tensor]]=None,
               prompt_emb:Optional[List[torch.Tensor]]=None,
               null_emb:Optional[List[torch.Tensor]]=None):

        imgH, imgW = img_shape if img_shape is not None else (1024, 1024)

        # encode text prompts
        with torch.no_grad():
            if prompt_emb is None:
                prompt_emb, pooled_emb = self.encode_prompt(prompts, batch_size)
            else:
                prompt_emb, pooled_emb = prompt_emb[0], prompt_emb[1]

            prompt_emb.to(self.transformer.device)
            pooled_emb.to(self.transformer.device)

            if null_emb is None:
                null_prompt_emb, null_pooled_emb = self.encode_prompt([""], batch_size)
            else:
                null_prompt_emb, null_pooled_emb = null_emb[0], null_emb[1]

            null_prompt_emb.to(self.transformer.device)
            null_pooled_emb.to(self.transformer.device)

        # initialize latent
        if latent is None:
            z = self.initialize_latent((imgH, imgW), batch_size)
        else:
            z = latent

        # timesteps (default option. You can make your custom here.)
        self.scheduler.config.shift = 4.0
        self.scheduler.set_timesteps(NFE, device=self.device)
        timesteps = self.scheduler.timesteps
        sigmas = timesteps / self.scheduler.config.num_train_timesteps

        # Solve ODE
        pbar = tqdm(timesteps, total=NFE, desc='SD3-FlowChef')
        for i, t in enumerate(pbar):
            timestep = t.expand(z.shape[0]).to(self.device)

            with torch.no_grad():
                pred_v = self.predict_vector(z, timestep, prompt_emb, pooled_emb)
                if cfg_scale != 1.0:
                    pred_null_v = self.predict_vector(z, timestep, null_prompt_emb, null_pooled_emb)
                else:
                    pred_null_v = 0.0

            sigma = sigmas[i]
            sigma_next = sigmas[i+1] if i+1 < NFE else 0.0

            # denoising
            z0t = z - sigma * (pred_null_v + cfg_scale * (pred_v-pred_null_v))
            z1t = z + (1-sigma) * (pred_null_v + cfg_scale * (pred_v-pred_null_v))
            delta = sigma - sigma_next

            if i < NFE:
                grad = self.data_consistency(z0t, operator, measurement, task=task)

            # renoising
            z = z0t + (sigma-delta) * (z1t - z0t) - step_size*grad

        # decode
        with torch.no_grad():
            img = self.decode(z)
        return img

@register_solver('psld')
class SD3PSLD(SD3Euler):
    def sample(self, measurement, operator, task,
               prompts: List[str], NFE:int,
               img_shape: Optional[Tuple[int]]=None,
               cfg_scale: float=1.0, batch_size: int = 1,
               step_size: float=50.0,
               latent:Optional[List[torch.Tensor]]=None,
               prompt_emb:Optional[List[torch.Tensor]]=None,
               null_emb:Optional[List[torch.Tensor]]=None):

        imgH, imgW = img_shape if img_shape is not None else (1024, 1024)

        # encode text prompts
        with torch.no_grad():
            if prompt_emb is None:
                prompt_emb, pooled_emb = self.encode_prompt(prompts, batch_size)
            else:
                prompt_emb, pooled_emb = prompt_emb[0], prompt_emb[1]

            prompt_emb.to(self.transformer.device)
            pooled_emb.to(self.transformer.device)

            if null_emb is None:
                null_prompt_emb, null_pooled_emb = self.encode_prompt([""], batch_size)
            else:
                null_prompt_emb, null_pooled_emb = null_emb[0], null_emb[1]

            null_prompt_emb.to(self.transformer.device)
            null_pooled_emb.to(self.transformer.device)

        # initialize latent
        if latent is None:
            z = self.initialize_latent((imgH, imgW), batch_size)
        else:
            z = latent

        # timesteps (default option. You can make your custom here.)
        self.scheduler.config.shift = 4.0
        self.scheduler.set_timesteps(NFE, device=self.device)
        timesteps = self.scheduler.timesteps
        sigmas = timesteps / self.scheduler.config.num_train_timesteps

        # Solve ODE
        pbar = tqdm(timesteps, total=NFE, desc='SD3-PSLD')
        for i, t in enumerate(pbar):
            timestep = t.expand(z.shape[0]).to(self.device)

            z = z.requires_grad_(True)
            pred_v = self.predict_vector(z, timestep, prompt_emb, pooled_emb)
            if cfg_scale != 1.0:
                pred_null_v = self.predict_vector(z, timestep, null_prompt_emb, null_pooled_emb)
            else:
                pred_null_v = 0.0
            pred_v = pred_null_v + cfg_scale * (pred_v - pred_null_v)

            sigma = sigmas[i]
            sigma_next = sigmas[i+1] if i+1 < NFE else 0.0

            # denoising
            z0t = z - sigma * pred_v
            z1t = z + (1-sigma) * pred_v
            delta = sigma - sigma_next

            # DC & goodness of z0t
            x_pred = self.decode(z0t).float()
            y_pred = operator.A(x_pred)
            y_residue = torch.linalg.norm((y_pred-measurement).view(1, -1))

            if "sr" in task:
                ortho_proj = x_pred.reshape(1, -1) - operator.A_pinv(y_pred).reshape(1, -1)
                parallel_proj = operator.A_pinv(measurement).reshape(1, -1)
            else:
                ortho_proj = x_pred.reshape(1, -1) - operator.At(y_pred).reshape(1, -1)
                parallel_proj = operator.At(measurement).reshape(1, -1)
            proj = parallel_proj + ortho_proj

            recon_z = self.encode(proj.reshape(1, 3, imgH, imgW).half())
            z0_residue = torch.linalg.norm((z0t - recon_z).view(1, -1))

            residue = 1.0 * y_residue + 0.1 * z0_residue
            grad = torch.autograd.grad(residue, z)[0]

            # renoising
            z = z0t + (sigma-delta) * (z1t - z0t) - step_size*grad
            z.detach()

        # decode
        with torch.no_grad():
            img = self.decode(z)
        return img
