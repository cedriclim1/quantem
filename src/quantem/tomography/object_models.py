import weakref
from abc import abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Generator, Optional, cast

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from tqdm.auto import tqdm

from quantem.core.io.serialize import AutoSerialize
from quantem.core.ml.constraints import BaseConstraints, Constraints
from quantem.core.ml.ddp import DDPMixin
from quantem.core.ml.dist_utils import is_model_parallel
from quantem.core.ml.loss_functions import get_loss_module
from quantem.core.ml.models.kplanes import KPlanesTILTED, KPlanesTILTEDShard
from quantem.core.ml.models.model_base import PlanarDecompositionModel
from quantem.core.ml.s3im import S3IMLoss
from quantem.core.ml.optimizer_mixin import OptimizerMixin
from quantem.core.utils.rng import RNGMixin
from quantem.tomography.dataset_models import (
    TomographyINRPretrainDataset,
    validate_distortion_params,
)
from quantem.tomography.tomography_context import ReconstructionContext, record_soft_term
from quantem.tomography.utils import tv_loss_vol_sq


def _tomography_autocast(device: torch.device | str, use_bfloat16: bool):
    """BF16 autocast context for the INR model forward; a no-op unless enabled on CUDA."""
    device = torch.device(device)
    enabled = bool(
        use_bfloat16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    )
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def _to_fp32(t: torch.Tensor) -> torch.Tensor:
    """Upcast a reduced-precision (autocast) model output to FP32; FP32/FP64 pass through."""
    return t if t.dtype in (torch.float32, torch.float64) else t.float()


class ObjConstraintParams:
    """
    Namespace class for object reconstruction constraint dataclasses and parsing utilities.

    Contains constraint definitions for pixelated and implicit neural representation
    (INR) object types, along with a factory method for instantiating the appropriate
    class from a configuration dictionary.

    Supported constraint types
    --------------------------
    ObjPixelatedConstraints
        Constraints for a voxel-grid (pixelated) object representation.
    ObjINRConstraints
        Constraints for a network-parameterized (INR) object representation;
        adds a sparsity term not present in the pixelated variant.

    Examples
    --------
    >>> ObjConstraintParams.parse_dict({"name": "obj_pixelated", "tv_vol": 0.01})
    ObjPixelatedConstraints(positivity=True, shrinkage=0.0, tv_vol=0.01)
    >>> ObjConstraintParams.parse_dict({"type": "obj_inr", "sparsity": 0.05})
    ObjINRConstraints(positivity=True, shrinkage=0.0, tv_vol=0.0, sparsity=0.05)
    """

    @dataclass
    class ObjPixelatedConstraints(Constraints):
        """
        Constraints for a pixelated (voxel-grid) object representation.

        Attributes
        ----------
        positivity : bool
            If ``True``, enforces non-negative values in the reconstruction.
        shrinkage : float
            Shrinkage regularization strength; pushes values toward zero.
        tv_vol : float
            Total variation regularization weight for the 3-D volume.
        soft_constraint_keys : list[str]
            Constraint fields penalized softly during optimization.
        hard_constraint_keys : list[str]
            Constraint fields enforced strictly during optimization.
        """

        positivity: bool = True
        shrinkage: float = 0.0
        tv_vol: float = 0.0
        _name: str = "obj_pixelated"

        soft_constraint_keys = ["tv_vol"]
        hard_constraint_keys = ["positivity", "shrinkage"]

    @dataclass
    class ObjINRConstraints(Constraints):
        """
        Constraints for an implicit neural representation (INR) object.

        Extends pixelated constraints with an additional sparsity term suited
        to the continuous, network-parameterized object representation.

        Attributes
        ----------
        positivity : bool
            If ``True``, enforces non-negative values in the reconstruction.
        shrinkage : float
            Shrinkage regularization strength; pushes values toward zero.
        tv_vol : float
            Total variation regularization weight for the 3-D volume.
        sparsity : float
            Weight of an L1 penalty on the integrated projections ``ctx.pred`` (mean absolute
            predicted pixel value). For a non-negative density this equals the density L1
            norm along the batch rays up to the ray step scale.
        distortion : float
            Weight of the Mip-NeRF 360 distortion loss (Eq. 15) on the per-sample ray
            weights ``w_k = sigma_k * ds``; see ``TomographyINRDataset.ray_distortion``.
        distortion_norm : str
            Per-ray normalisation of the distortion loss: ``"target"`` divides by the
            squared measured projection, ``"pred"`` by the squared detached predicted
            projection, ``"none"`` leaves it raw.
        distortion_eps_rel : float
            Relative floor of the distortion normaliser, ``eps = eps_rel**2 * mean(y**2)``.
        soft_constraint_keys : list[str]
            Constraint fields penalized softly during optimization.
        hard_constraint_keys : list[str]
            Constraint fields enforced strictly during optimization.
        """

        positivity: bool = True
        shrinkage: float = 0.0
        cylindrical_mask: bool = False
        tv_vol: float = 0.0
        sparsity: float = 0.0
        # S3IM (stochastic structural similarity) multiplex loss. s3im_weight is
        # the penalty weight; the rest are config for the SSIM patch (paper defaults).
        s3im_weight: float = 0.0
        s3im_repeat_time: int = 10
        s3im_kernel: int = 4
        s3im_value_range: float = 1.0
        s3im_end_weight: float | None = None
        distortion: float = 0.0
        distortion_norm: str = "target"
        distortion_eps_rel: float = 0.05
        _name: str = "obj_inr"

        soft_constraint_keys = ["tv_vol", "sparsity", "s3im_weight", "distortion"]
        hard_constraint_keys = ["positivity", "shrinkage", "cylindrical_mask"]

        def __post_init__(self):
            validate_distortion_params(self.distortion_norm, self.distortion_eps_rel)

    @dataclass
    class ObjTensorDecompConstraints(Constraints):
        """
        Constraints for a tensor decomposition object representation.

        Attributes
        ----------
        positivity : bool
            If ``True``, enforces non-negative values in the reconstruction.
        shrinkage : float
            Shrinkage regularization strength; pushes values toward zero.
        tv_vol : float
            Total variation regularization weight for the 3-D volume.
        tv_plane : float
            Total variation regularization weight on the factor planes (on the 1-D
            factor lines for CPTilted).
        sparsity : float
            Weight of an L1 penalty on the per-sample densities ``ctx.all_densities``.
        l21_plane : float
            Weight of the TILTED group-sparsity penalty (``FactoredGrid.l12_cost``): the
            mean, over every level and every plane or line group (first grid axis), of the
            RMS of that group's features.
        distortion : float
            Weight of the Mip-NeRF 360 distortion loss (Eq. 15) on the per-sample ray
            weights ``w_k = sigma_k * ds``; see ``TomographyINRDataset.ray_distortion``.
        distortion_norm : str
            Per-ray normalisation of the distortion loss: ``"target"``, ``"pred"`` or
            ``"none"``.
        distortion_eps_rel : float
            Relative floor of the distortion normaliser, ``eps = eps_rel**2 * mean(y**2)``.
        soft_constraint_keys : list[str]
            Constraint fields penalized softly during optimization.
        hard_constraint_keys : list[str]
            Constraint fields enforced strictly during optimization.
        """

        positivity: bool = True
        shrinkage: float = 0.0
        cylindrical_mask: bool = False
        tv_vol: float = 0.0
        tv_plane: float = 0.0
        tv_plane_norm: str = "l2"
        tv_plane_eps: float = 1e-8
        sparsity: float = 0.0
        # Wedge-aware anisotropic volume TV: per-axis (z,y,x) weight multipliers applied to
        # the volume-TV gradient norm. None => isotropic (original behaviour). Penalizing the
        # missing-wedge (y/z) directions more than the resolved (x) direction suppresses
        # streak/elongation artifacts without blurring the well-resolved in-plane structure.
        tv_vol_aniso: tuple | None = None
        # S3IM (stochastic structural similarity) multiplex loss. s3im_weight is
        # the penalty weight; the rest are config for the SSIM patch (paper defaults).
        s3im_weight: float = 0.0
        s3im_repeat_time: int = 10
        s3im_kernel: int = 4
        s3im_value_range: float = 1.0
        s3im_end_weight: float | None = None
        l21_plane: float = 0.0
        distortion: float = 0.0
        distortion_norm: str = "target"
        distortion_eps_rel: float = 0.05
        _name: str = "obj_tensor_decomp"

        soft_constraint_keys = [
            "tv_vol",
            "tv_plane",
            "sparsity",
            "s3im_weight",
            "l21_plane",
            "distortion",
        ]
        hard_constraint_keys = ["positivity", "shrinkage", "cylindrical_mask"]

        def __post_init__(self):
            validate_distortion_params(self.distortion_norm, self.distortion_eps_rel)
            if self.tv_plane_norm not in ("l2", "l1"):
                raise ValueError(
                    f"tv_plane_norm must be 'l2' or 'l1', got {self.tv_plane_norm!r}"
                )
            if self.tv_plane_eps <= 0:
                raise ValueError(f"tv_plane_eps must be > 0, got {self.tv_plane_eps!r}")

    @classmethod
    def parse_dict(
        cls, d: dict
    ) -> "ObjConstraintParams.ObjPixelatedConstraints | ObjConstraintParams.ObjINRConstraints | ObjConstraintParams.ObjTensorDecompConstraints":
        """
        Instantiate an object constraint dataclass from a configuration dictionary.

        The dictionary must contain a ``'name'`` or ``'type'`` key identifying
        which constraint class to construct. All remaining keys are forwarded as
        keyword arguments to the selected dataclass.

        Parameters
        ----------
        d : dict
            Configuration dictionary. Must include ``'name'`` or ``'type'``
            with one of the following values (case-insensitive):

            - ``'obj_pixelated'`` → :class:`ObjPixelatedConstraints`
            - ``'obj_inr'`` → :class:`ObjINRConstraints`

            The value may also be a class ``type`` object, in which case its
            ``__name__`` is used after lower-casing.

        Returns
        -------
        ObjPixelatedConstraints or ObjINRConstraints
            An instance of the appropriate object constraint dataclass.

        Raises
        ------
        ValueError
            If neither ``'name'`` nor ``'type'`` is present, if the value is not
            a string or type, or if the name does not match any known object
            constraint type.
        """
        d = dict(d)
        name = d.pop("name", None)
        type_ = d.pop("type", None)
        name = name or type_
        if name is None:
            raise ValueError("Must provide either 'name' or 'type' key")
        if isinstance(name, type):
            name = name.__name__.lower()
        elif isinstance(name, str):
            name = name.lower()
        else:
            raise ValueError(f"Unknown object constraint type: {name}")
        if name == "obj_pixelated":
            return ObjConstraintParams.ObjPixelatedConstraints(**d)
        elif name == "obj_inr":
            return ObjConstraintParams.ObjINRConstraints(**d)
        elif name == "obj_tensor_decomp":
            return ObjConstraintParams.ObjTensorDecompConstraints(**d)
        else:
            raise ValueError(f"Unknown object constraint type: {name.lower()}")


ObjConstraintsType = (
    ObjConstraintParams.ObjPixelatedConstraints
    | ObjConstraintParams.ObjINRConstraints
    | ObjConstraintParams.ObjTensorDecompConstraints
)


def _unwrap(model: nn.Module | nn.parallel.DistributedDataParallel) -> PlanarDecompositionModel:
    """Unwrap to the underlying tensor-decomposition module.

    Strips the DistributedDataParallel wrapper (``.module``) and the ``torch.compile``
    wrapper (``OptimizedModule._orig_mod``), in either order, at most four levels deep.
    """
    for _ in range(4):
        if isinstance(model, nn.parallel.DistributedDataParallel):
            model = model.module
        elif hasattr(model, "_orig_mod"):
            model = model._orig_mod
        else:
            break
    return cast(PlanarDecompositionModel, model)


class ObjectBase(AutoSerialize, nn.Module, RNGMixin, OptimizerMixin):
    DEFAULT_LRS = {
        "object": 8e-6,
    }
    _token = object()
    """
    Base class for all ObjectModels to inherit from.
    """

    def __init__(
        self,
        shape: tuple[int, int, int],  # pyright: ignore[reportRedeclaration]
        device: str = "cpu",
        rng: np.random.Generator | int | None = None,
        _token: object | None = None,
    ):
        if _token is not self._token:
            raise RuntimeError("Use a factory method to instantiate this class.")

        self._shape = shape

        # Initialize dependencies
        nn.Module.__init__(self)
        RNGMixin.__init__(self, rng=rng, device=device)
        OptimizerMixin.__init__(self)

        # --- Instantiation ----

    # --- Properties ---
    @property
    def shape(self) -> tuple[int, int, int]:
        """
        Shape of the object (x, y, z).
        """
        return self._shape

    @shape.setter
    def shape(self, new_shape: tuple[int, int, int]):
        self._shape = new_shape

    @property
    def obj(self) -> torch.Tensor:
        """
        Returns the object, should be implemented in subclasses.
        """
        raise NotImplementedError

    @property
    def model(self) -> nn.Module:
        """
        Returns the model, should be implemented in subclasses.
        """
        raise NotImplementedError

    @property
    def dtype(self) -> torch.dtype:
        """
        Returns the dtype of the object.
        """
        raise NotImplementedError

    @abstractmethod
    def forward(self, coords: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass, should be implemented in subclasses. Note for any nn.Module this is
        a required method.
        """
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """
        Reset the object, should be implemented in subclasses.
        """
        raise NotImplementedError

    @property
    def params(self) -> Generator[torch.nn.Parameter, None, None]:
        """
        Get the parameters that should be optimized for this model.

        Should be implemented in subclasses.
        """
        raise NotImplementedError

    # --- Helper Functions ---
    def get_optimization_parameters(self) -> "dict[str, list[torch.Tensor]]":
        """Default: a single param group keyed by DEFAULT_OPTIMIZER_KEY.

        Hyperparameters are baked by ``set_optimizer``, not here — return only the tensors.
        """
        return {self.DEFAULT_OPTIMIZER_KEY: list(self.params)}

    @abstractmethod  # Each subclass should implement this.
    def to(self, device: str | torch.device):
        """
        Move the object to a device
        """

        raise NotImplementedError


class ObjectConstraints(BaseConstraints, ObjectBase):  # TODO: Ask Arthur why we still need this
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @abstractmethod
    def get_tv_loss(self, ctx: ReconstructionContext) -> torch.Tensor:
        """
        Get the TV loss for the object model. Must be implemented in each subclass.
        """
        raise NotImplementedError


class ObjectPixelated(ObjectConstraints):
    """
    Object model for pixelated objects.

    Supports: Conventional algorithms (SIRT, FBP), and AD-based reconstructions.
    """

    DEFAULT_CONSTRAINTS = ObjConstraintParams.ObjPixelatedConstraints()

    def __init__(
        self,
        shape: tuple[int, int, int],
        device: str = "cpu",
        rng: np.random.Generator | int | None = None,
    ):
        super().__init__(
            shape=shape,
            device=device,
            rng=rng,
            _token=self._token,
        )
        self.constraints: ObjConstraintsType = self.DEFAULT_CONSTRAINTS.copy()

    # --- Instantiation ----
    @classmethod
    def from_uniform(
        cls,
        shape: tuple[int, int, int],
        device: str = "cpu",
        rng: np.random.Generator | int | None = None,
    ):
        # Initialize a torch.zeros volume with the given shape
        obj = torch.zeros(shape, device=device, dtype=torch.float32)
        obj_model = cls(shape=shape, device=device, rng=rng)
        obj_model._obj = obj
        return obj_model

    @classmethod
    def from_array(
        cls,
        initial_obj: torch.Tensor | np.ndarray,
        device: str = "cpu",
        rng: np.random.Generator | int | None = None,
    ):
        obj_model = cls(shape=initial_obj.shape, device=device, rng=rng)
        if isinstance(initial_obj, np.ndarray):
            initial_obj = torch.tensor(initial_obj, dtype=torch.float32)
        else:
            initial_obj = initial_obj.clone()
        obj_model._obj = initial_obj.to(device)
        return obj_model

    # --- Properties ----
    @property
    def obj(self) -> torch.Tensor:
        return self.apply_hard_constraints(
            self._obj
        )  # TODO: Normalization factor to ensure object agrees with INR.

    @obj.setter
    def obj(self, obj: torch.Tensor):
        self._obj = obj

    @property
    def obj_view(self) -> np.ndarray:
        return self.obj.cpu().unsqueeze(0).numpy()

    # @property
    # def soft_loss(self) -> torch.Tensor:
    #     return self.apply_soft_constraints(self._obj)

    @property
    def name(self) -> str:
        return "obj_pixelated"

    @property
    def obj_type(self) -> str:
        return "pixelated"

    @property
    def dtype(self) -> torch.dtype:
        return self._obj.dtype

    def apply_hard_constraints(
        self,
        pred: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply hard constraints to the object model.

        Only hard constraint here is the positivity and shrinkage. TODO: Add the other hard constraints.
        """
        obj2 = pred.clone()
        if self.constraints.positivity:
            obj2 = torch.clamp(obj2, min=0.0, max=None)
        if self.constraints.shrinkage:
            obj2 = torch.max(obj2 - self.constraints.shrinkage, torch.zeros_like(obj2))

        # TODO: Need to implement the other hard constraints: Fourier Filter and Circular Mask.
        return obj2

    def apply_soft_constraints(self, ctx: ReconstructionContext) -> torch.Tensor:
        assert ctx.obj is not None, "ObjectPixelated requires ctx.obj to be set"
        soft_loss = torch.tensor(0.0, device=ctx.obj.device, dtype=ctx.obj.dtype)
        if self.constraints.tv_vol > 0:
            tv_loss = self.get_tv_loss(ctx)
            soft_loss = soft_loss + tv_loss
        return soft_loss

    # --- Forward method ---
    def forward(self, coords=None) -> torch.Tensor:
        return self.obj

    # --- Defining the TV loss ---
    def get_tv_loss(self, ctx: ReconstructionContext) -> torch.Tensor:
        assert ctx.obj is not None, "ObjectPixelated requires ctx.obj to be set"
        # TV over the three trailing spatial dims, leaving any leading channel/batch axes
        # intact. Works for a 3-D volume, obj_view's [1, D, H, W], and a multimodal
        # [C, D, H, W] (channels = elemental compositions), matching the INR / tensor-decomp
        # convention where the object carries a leading channel dimension. tv_loss_vol_sq
        # dispatches to the fused quantem-cuda kernel when available.
        tv_loss = tv_loss_vol_sq(ctx.obj)

        return tv_loss * self.constraints.tv_vol / ctx.obj.numel()

    # --- Helper Functions ---
    def to(self, device: str | torch.device):
        if isinstance(device, str):
            device = torch.device(device)
        self._device = device
        self._obj = self._obj.to(device)
        self.reconnect_optimizer_to_parameters()
        return self


# torch.compile artifacts keyed by the live model object. Kept outside the
# instances so AutoSerialize never sees them and reset()/rebuild_model()
# (which swap the model object) naturally invalidate the cache.
_compiled_forward_cache: "weakref.WeakKeyDictionary[nn.Module, Callable]" = (
    weakref.WeakKeyDictionary()
)


class ObjectINR(ObjectConstraints, DDPMixin):
    DEFAULT_CONSTRAINTS = ObjConstraintParams.ObjINRConstraints()
    VOLUME_CHUNK_SIZE = 2**19

    def __init__(
        self,
        shape: tuple[int, int, int],
        device: str = "cpu",
        rng: np.random.Generator | int | None = None,
        model: nn.Module | None = None,
        compile_model: bool = False,
        _token: object | None = None,
    ):
        super().__init__(
            shape=shape,
            device=device,
            rng=rng,
            _token=self._token,
        )
        self._pretrain_losses = []
        self._pretrain_lrs = []
        self._compile_model = bool(compile_model)
        self.constraints: ObjConstraintParams.ObjINRConstraints = self.DEFAULT_CONSTRAINTS.copy()
        # Register the network submodule (important: real nn.Module attribute)
        if model is not None:
            self.setup_distributed(device=device)
            self._model = self.distribute_model(model)

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        shape: tuple[int, int, int],
        device: str = "cpu",
        rng: np.random.Generator | int | None = None,
        compile_model: bool = False,
    ):
        obj_model = cls(
            shape=shape,
            device=device,
            rng=rng,
            model=model,  # ✅ build/register in __init__
            compile_model=compile_model,
        )

        obj_model.setup_distributed(device=device)
        obj_model.to(device)
        return obj_model

    def _model_call(self, coords: torch.Tensor) -> torch.Tensor:
        """Invoke the model, through torch.compile when compile_model was set.

        Compiles the bound __call__ (a plain function, so nothing extra is
        registered on the module tree or picked up by AutoSerialize) and
        caches per model object.
        """
        model = self.model
        if not getattr(self, "_compile_model", False):
            return model(coords)
        fn = _compiled_forward_cache.get(model)
        if fn is None:
            fn = torch.compile(model.__call__)
            _compiled_forward_cache[model] = fn
        return fn(coords)

    # --- Properties ---

    @property
    def model(self) -> nn.Module | nn.parallel.DistributedDataParallel:
        """
        Returns the INR model.
        """
        return self._model

    # @model.setter
    # def model(self, model: "nn.Module"):
    #     """
    #     This doesn't work -- can't have setters for torch sub modules
    #     https://github.com/pytorch/pytorch/issues/52664

    #     For now, upon initialization private variable `._model` is set to the built model.
    #     """
    #     raise RuntimeError("\n\n\nsetting model, this shouldn't be reachable???\n\n\n")

    @property
    def obj(self) -> torch.Tensor:
        return self._obj

    @obj.setter
    def obj(self, obj: torch.Tensor):
        self._obj = obj

    @property
    def obj_view(self) -> np.ndarray:
        """
        Returns the object as a view of the x, y, z axes.

        Matches the axes of conventionally reconstructed objects, this is the object that will be saved.
        """
        self.create_volume()
        return self._obj.cpu().numpy().transpose(0, 1, 3, 2)

    def apply_soft_constraints(
        self,
        ctx: ReconstructionContext,
    ) -> torch.Tensor:
        """Return the summed weighted soft-constraint loss for one training batch.

        Each enabled term is also written (detached) into ``ctx.soft_terms`` when the
        caller supplied that dict; the returned total does not depend on it.
        """
        device = ctx.coords.device if ctx.coords is not None else self._device
        soft_loss = torch.tensor(0.0, device=device)
        if self.constraints.tv_vol > 0:
            assert ctx.coords is not None, (
                "coords must be provided for INR object model to compute the TV loss"
            )
            tv_vol_loss = self.get_tv_loss(ctx)
            record_soft_term(ctx, "tv_vol", tv_vol_loss)
            soft_loss += tv_vol_loss

        if (
            isinstance(self.constraints, ObjConstraintParams.ObjINRConstraints)
            and self.constraints.sparsity > 0
        ):  # NOTE: For the linter, I must make this :)
            assert ctx.pred is not None, (
                "pred must be provided for INR object model to compute the sparsity loss"
            )
            sparsity_loss = self.constraints.sparsity * ctx.pred.abs().mean()
            record_soft_term(ctx, "sparsity", sparsity_loss)
            soft_loss += sparsity_loss

        if getattr(self.constraints, "s3im_weight", 0.0) > 0:
            s3im_loss = self.get_s3im_loss(ctx)
            record_soft_term(ctx, "s3im", s3im_loss)
            soft_loss += s3im_loss

        if getattr(self.constraints, "distortion", 0.0) > 0:
            distortion_loss = self.get_distortion_loss(ctx)
            record_soft_term(ctx, "distortion", distortion_loss)
            soft_loss += distortion_loss

        return soft_loss

    def get_distortion_loss(self, ctx: ReconstructionContext) -> torch.Tensor:
        """Weight the dataset-computed ray distortion loss ``ctx.distortion``.

        The unweighted value must be computed by ``TomographyINRDataset.ray_distortion``
        before ``integrate_rays`` consumes the per-batch ray metadata.
        """
        if ctx.distortion is None:
            raise ValueError(
                "constraints.distortion > 0 but ctx.distortion is None; the training loop "
                "must call dset.ray_distortion before integrate_rays and pass the result."
            )
        return self.constraints.distortion * ctx.distortion

    def apply_hard_constraints(self, pred: torch.Tensor) -> torch.Tensor:
        """
        Apply hard constraints to the predicted values of the INR model.
        """

        if self.constraints.positivity:
            pred = torch.clamp(pred, min=0.0, max=None)
        if self.constraints.shrinkage:
            pred = torch.max(pred - self.constraints.shrinkage, torch.zeros_like(pred))

        return pred

    def sample_tv_tap_coords(self, coords: torch.Tensor) -> Optional[torch.Tensor]:
        """Hook for the training loop: returns None (INR TV uses autograd, no tap merging)."""
        return None

    # --- Define get_tv_loss ---

    def get_tv_loss(self, ctx: ReconstructionContext) -> torch.Tensor:
        """
        Compute the total variation loss for the INR model.
        """
        assert ctx.coords is not None, "coords must be provided for INR object model"
        num_tv_samples = min(10_000, ctx.coords.shape[0])
        tv_indices = torch.randperm(ctx.coords.shape[0], device=ctx.coords.device)[:num_tv_samples]

        tv_coords = ctx.coords[tv_indices].detach().requires_grad_(True)
        tv_densities_recomputed = self.model(tv_coords)
        if isinstance(tv_densities_recomputed, tuple):
            tv_densities_recomputed = tv_densities_recomputed[0]

        # Ensure shape is [num_samples, num_channels]
        if tv_densities_recomputed.dim() == 1:
            tv_densities_recomputed = tv_densities_recomputed.unsqueeze(-1)

        # Compute gradients for each channel
        grad_outputs = torch.autograd.grad(
            outputs=tv_densities_recomputed,
            inputs=tv_coords,
            grad_outputs=torch.ones_like(tv_densities_recomputed),
            create_graph=True,
        )[0]  # Shape: [num_samples, coord_dim]

        # Compute TV loss - gradient magnitude per sample
        grad_norm = torch.norm(grad_outputs, dim=1)  # Shape: [num_samples]
        return self.constraints.tv_vol * grad_norm.mean()

    # --- Define get_s3im_loss ---

    def get_s3im_loss(self, ctx: ReconstructionContext) -> torch.Tensor:
        """
        Compute the weighted S3IM (stochastic structural similarity) multiplex loss
        between the predicted and measured projection pixels of the batch.

        S3IM consumes the already-computed ``ctx.pred`` (kept attached to the graph)
        and ``ctx.target`` -- it does NOT re-evaluate the model, so it adds no extra
        forward pass and is covered by the single backward of the reconstruction step.
        """
        assert ctx.pred is not None, "pred must be provided to compute the S3IM loss"
        assert ctx.target is not None, "target must be provided to compute the S3IM loss"

        # Lazily build the (paramless) SSIM module and cache it without registering it
        # as an nn.Module submodule (avoids perturbing state_dict / AutoSerialize / DDP).
        s3im = getattr(self, "_s3im", None)
        if s3im is None:
            s3im = S3IMLoss(
                repeat_time=self.constraints.s3im_repeat_time,
                kernel_size=self.constraints.s3im_kernel,
                value_range=self.constraints.s3im_value_range,
            ).to(ctx.pred.device)
            object.__setattr__(self, "_s3im", s3im)

        w = float(self.constraints.s3im_weight)
        w_end = getattr(self.constraints, "s3im_end_weight", None)
        if w_end is not None:
            prog = float(getattr(_unwrap(self.model), "_progress", 0.0))
            w = float(w_end) + 0.5 * (w - float(w_end)) * float(1.0 + np.cos(np.pi * prog))
        return w * s3im(ctx.pred, ctx.target)

    # --- Optimization Parameters ---
    @property
    def params(self) -> Generator[torch.nn.Parameter, None, None]:
        return self.model.parameters()  # type: ignore[attr-defined]

    # Pretraining
    @property
    def pretrained_weights(self) -> dict[str, torch.Tensor]:
        """get the pretrained weights of the INR model"""
        return self._pretrained_weights

    def _set_pretrained_weights(self, model: "torch.nn.Module"):
        """set the pretrained weights of the INR model"""
        if not isinstance(model, torch.nn.Module):
            raise TypeError(f"Pretrained model must be a torch.nn.Module, got {type(model)}")
        self._pretrained_weights = deepcopy(model.state_dict())

    @property
    def pretrain_target(self) -> TomographyINRPretrainDataset:
        """get the pretrain target"""
        return self._pretrain_target

    @pretrain_target.setter
    def pretrain_target(self, target: TomographyINRPretrainDataset):
        """set the pretrain target"""
        self._pretrain_target = target

    @property
    def dtype(self) -> torch.dtype:
        """
        Returns the dtype of the object.
        """
        # TODO: This is a temporary solution to get the dtype of the object.
        return torch.float32

    # --- Helper Functions ---
    def rebuild_model(self):
        self._model = self.distribute_model(self._model)

    # Reset method that goes back to the pretrained weights.
    def reset(self):
        """reset the model to the pretrained weights"""
        self.model.load_state_dict(self._pretrained_weights.copy())
        self._model = self.distribute_model(
            self.model
        )  # Maybe add a check to see if distributed or not, but not very computationally expensive to do this.

    # --- Forward Method ---

    def _support_mask(self, coords: torch.Tensor) -> torch.Tensor:
        """Spatial support mask on normalized [-1, 1]^3 coordinates.

        Always enforces the [-1, 1]^3 cube; when ``constraints.cylindrical_mask`` is True,
        additionally enforces the inscribed cylinder around the tilt axis (coords[:, 0]),
        i.e., ``coords[:, 1]**2 + coords[:, 2]**2 <= 1.0``.
        """
        valid = (
            (coords[:, 0] >= -1)
            & (coords[:, 0] <= 1)
            & (coords[:, 1] >= -1)
            & (coords[:, 1] <= 1)
            & (coords[:, 2] >= -1)
            & (coords[:, 2] <= 1)
        )
        if getattr(self.constraints, "cylindrical_mask", False):
            valid = valid & ((coords[:, 1].pow(2) + coords[:, 2].pow(2)) <= 1.0)
        return valid.float()

    def forward(self, coords: Optional[torch.Tensor] = None) -> torch.Tensor:
        """forward pass for the INR model"""
        assert coords is not None, "ObjectINR.forward requires coords"

        # TV's autograd.grad recompute stays on the eager model (double
        # backward through compiled graphs is not reliable); only this main
        # forward goes through the compiled path.
        all_densities = _to_fp32(self._model_call(coords))

        if all_densities.dim() > 1:
            all_densities = all_densities.squeeze(-1)
        valid_mask = self._support_mask(coords)

        if all_densities.dim() > 1:
            valid_mask = valid_mask.unsqueeze(-1)
        # Multi-dimensional mask
        all_densities = all_densities * valid_mask

        all_densities = self.apply_hard_constraints(all_densities)

        return all_densities

    def forward_with_tv_taps(
        self, coords: torch.Tensor, tap_coords: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Single model call covering the main batch and the volume-TV tap points.

        The out-of-bounds mask and hard constraints apply to the main chunk
        only; tap densities are returned raw (border-clamped), matching the
        fallback path in ``get_volume_tv_loss``.
        """
        merged = self.model(torch.cat([coords, tap_coords], dim=0))
        if isinstance(merged, tuple):
            merged = merged[0]
        merged = _to_fp32(merged)
        main, taps = merged[: coords.shape[0]], merged[coords.shape[0] :]

        if main.dim() > 1:
            main = main.squeeze(-1)
        valid_mask = self._support_mask(coords)
        if main.dim() > 1:
            valid_mask = valid_mask.unsqueeze(-1)
        main = main * valid_mask
        main = self.apply_hard_constraints(main)

        if taps.dim() == 1:
            taps = taps.unsqueeze(-1)
        return main, taps

    # Pretrain Loop

    def pretrain(
        self,
        pretrain_dataset: TomographyINRPretrainDataset,
        batch_size: int,
        reset: bool = False,
        num_iters: int = 10,
        num_workers: int = 0,
        optimizer_params: dict | None = None,
        scheduler_params: dict | None = None,
        loss_fn: Callable | str = "l1",
        verbose: bool = True,
        use_bfloat16: bool = True,
    ):
        """
        Pretrain the INR model to fit target volume.
        """

        if (
            pretrain_dataset is not None
        ):  # Need to make a check if there's already a pretrain dataset to not go through with the setup again.
            self.pretrain_dataset = pretrain_dataset
            (
                self.pretraining_dataloader,
                self.pretraining_sampler,
                self.pretraining_val_dataloader,
                self.pretraining_val_sampler,
            ) = self.setup_dataloader(pretrain_dataset, batch_size, num_workers=num_workers)

        if optimizer_params is not None:
            self.set_optimizer(optimizer_params)
        if scheduler_params is not None:
            self.set_scheduler(scheduler_params, num_iters)

        if reset:
            self.reset()

        loss_fn = get_loss_module(loss_fn, self.dtype)

        self._pretrain(
            num_iters=num_iters,
            loss_fn=loss_fn,
            verbose=verbose,
            use_bfloat16=use_bfloat16,
        )

    def _pretrain(
        self,
        num_iters: int,
        loss_fn: Callable,
        verbose: bool,
        use_bfloat16: bool,
    ):
        if self.optimizer is None:
            raise RuntimeError("Optimizer not set. Call set_optimizer() first.")
        if self.scheduler is None:
            raise RuntimeError("Scheduler not set. Call set_scheduler() first.")

        self.model.train()
        optimizer = self.optimizer
        scheduler = self.scheduler

        pbar = tqdm(range(num_iters), desc="Pretraining", disable=not verbose)
        for a0 in pbar:
            epoch_loss = 0
            for batch_idx, batch in enumerate[Any](self.pretraining_dataloader):
                coords = batch["coords"].to(self.device, non_blocking=True)
                target = batch["target"].to(self.device, non_blocking=True)

                with _tomography_autocast(self.device, use_bfloat16):
                    outputs = self.forward(coords)
                loss = loss_fn(outputs, target)

                loss.backward()
                epoch_loss += loss.item()

                # Clip gradients
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                optimizer.step()
                optimizer.zero_grad()

            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(epoch_loss)
                else:
                    scheduler.step()

            self._pretrain_losses.append(epoch_loss / len(self.pretraining_dataloader))
            print(
                f"Epoch {a0 + 1}/{num_iters}, Pretrain Loss: {epoch_loss / len(self.pretraining_dataloader):.4f}"
            )
            self._pretrain_lrs.append(optimizer.param_groups[0]["lr"])

    def create_volume(self, return_vol: bool = False, chunk_size: int | None = None):
        """Evaluate the grid in chunks of ``chunk_size`` points, capped by VOLUME_CHUNK_SIZE."""
        N = max(self._shape)
        if chunk_size is None:
            chunk_size = min(5 * N * N, self.VOLUME_CHUNK_SIZE)
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        with torch.no_grad():
            coords_1d = torch.linspace(-1, 1, N).to(self.device)
            model = _unwrap(self.model)
            # A model-parallel slice needs every rank on every voxel: its forward sums the
            # ranks' partial outputs, so the voxel split and gather below are skipped.
            world, rank = (1, 0) if is_model_parallel(model) else (self.world_size, self.global_rank)

            inference_batch_size = chunk_size
            total_samples = N**3
            samples_per_gpu = total_samples // world
            remainder = total_samples % world

            if rank < remainder:
                start_idx = rank * (samples_per_gpu + 1)
                end_idx = start_idx + samples_per_gpu + 1
            else:
                start_idx = rank * samples_per_gpu + remainder
                end_idx = start_idx + samples_per_gpu

            outputs_list = []
            for batch_start in range(start_idx, end_idx, inference_batch_size):
                batch_end = min(batch_start + inference_batch_size, end_idx)
                flat = torch.arange(batch_start, batch_end, device=coords_1d.device)
                batch_coords = torch.stack(
                    [coords_1d[flat // (N * N)], coords_1d[(flat // N) % N], coords_1d[flat % N]],
                    dim=-1,
                )

                batch_outputs = model(batch_coords)  # (B, C) or (B,) etc.

                if isinstance(batch_outputs, tuple):
                    batch_outputs = batch_outputs[0]
                if getattr(self.constraints, "cylindrical_mask", False):
                    sup = self._support_mask(batch_coords).to(batch_outputs.dtype)
                    if batch_outputs.dim() > 1:
                        sup = sup.unsqueeze(-1)
                    batch_outputs = batch_outputs * sup
                batch_outputs = self.apply_hard_constraints(batch_outputs)

                # Ensure shape is (B, C)
                if batch_outputs.dim() == 1:
                    batch_outputs = batch_outputs.unsqueeze(-1)  # (B, 1)

                outputs_list.append(batch_outputs.cpu())

            outputs = torch.cat(outputs_list, dim=0)  # (local_B, C)
            C = outputs.shape[-1]  # e.g. 5

            if world > 1:
                # gather variable-sized first dimension (local_B) while keeping channels
                local_B = outputs.shape[0]
                output_size = torch.tensor(local_B, device=self.device, dtype=torch.long)
                all_sizes = [
                    torch.zeros(1, device=self.device, dtype=torch.long)
                    for _ in range(world)
                ]
                dist.all_gather(all_sizes, output_size)
                max_size = max(size.item() for size in all_sizes)

                outputs_dev = outputs.to(self.device)  # (local_B, C)
                if local_B < max_size:
                    pad = torch.zeros(
                        (max_size - local_B, C),  # type: ignore
                        device=self.device,
                        dtype=outputs_dev.dtype,
                    )
                    outputs_padded = torch.cat([outputs_dev, pad], dim=0)  # (max_size, C)
                else:
                    outputs_padded = outputs_dev

                gathered_outputs = [
                    torch.empty((max_size, C), device=self.device, dtype=outputs_dev.dtype)  # type: ignore
                    for _ in range(world)
                ]
                dist.all_gather(gathered_outputs, outputs_padded.contiguous())

                trimmed_outputs = []
                for rank, size in enumerate(all_sizes):
                    trimmed_outputs.append(gathered_outputs[rank][: size.item(), :])

                pred_full = torch.cat(trimmed_outputs, dim=0).reshape(C, N, N, N).float()
            else:
                pred_full = outputs.reshape(C, N, N, N).float()

            if return_vol:
                return pred_full.detach().cpu()

            self._obj = pred_full.detach().cpu()

    def pretrain_from_volume(
        self,
        volume_xzy: np.ndarray | torch.Tensor,
        *,
        scale: float = 1.0,
        num_steps: int = 600,
        batch_size: int = 65536,
        optimizer_params: dict | None = None,
        loss_fn: str = "l2",
        use_bfloat16: bool = False,
        seed: int = 0,
        max_grad_norm: float = 1.0,
    ) -> dict[str, float]:
        """Fast GPU-resident DDP pretraining of an INR / KPlanesTILTED model to a 3D volume.

        ``volume_xzy`` must be in ``obj_view`` / FastTomo ``(X, Z, Y)`` axis order (shape
        ``(N, N, N)``). It is transposed ``(0, 2, 1)`` to match quantem's ``(x, y, z)``
        coordinate grid and multiplied by ``scale`` (typically ``(N / 2) / stack_q95`` so
        ray integration matches ``TomographyINRDataset.tilt_stack`` on step 0).
        """
        import time as _time

        t0 = _time.perf_counter()
        vol = np.asarray(volume_xzy, dtype=np.float32)
        if vol.ndim == 4 and vol.shape[0] == 1:
            vol = vol[0]
        if vol.ndim != 3 or len(set(vol.shape)) != 1:
            raise ValueError(f"pretrain_from_volume expects cubic 3D volume, got {vol.shape}")
        N = int(vol.shape[0])
        if tuple(self._shape) != (N, N, N):
            raise ValueError(f"volume shape {vol.shape} does not match object shape {self._shape}")

        # obj_view is transpose(0, 1, 3, 2) of (C, x, y, z); invert to (x, y, z).
        target_xyz = torch.from_numpy(np.ascontiguousarray(vol.transpose(0, 2, 1))).to(
            device=self.device, dtype=torch.float32
        )
        target_flat = target_xyz.reshape(-1) * float(scale)
        coords_1d = torch.linspace(-1.0, 1.0, N, device=self.device, dtype=torch.float32)
        total_voxels = N * N * N

        if optimizer_params is None:
            raise ValueError("pretrain_from_volume requires optimizer_params")
        self.set_optimizer(optimizer_params)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, int(num_steps)), eta_min=0.0
        )
        criterion = get_loss_module(loss_fn, self.dtype)

        model_unwrapped = _unwrap(self.model)
        mp = is_model_parallel(model_unwrapped)
        has_so3 = hasattr(model_unwrapped, "so3")
        r_init = model_unwrapped.so3.as_matrix().detach().clone() if has_so3 else None
        gen = torch.Generator(device=self.device)
        # Model-parallel shards must draw identical batches; DDP replicas draw distinct shards.
        gen.manual_seed(int(seed) if mp else int(seed) + 1009 * int(self.global_rank))

        self.model.train()
        last_loss = 0.0
        for _ in range(int(num_steps)):
            idx = torch.randint(0, total_voxels, (int(batch_size),), generator=gen, device=self.device)
            ix = idx // (N * N)
            iy = (idx // N) % N
            iz = idx % N
            coords = torch.stack([coords_1d[ix], coords_1d[iy], coords_1d[iz]], dim=-1)
            tgt = target_flat[idx]

            self.optimizer.zero_grad(set_to_none=True)
            with _tomography_autocast(self.device, use_bfloat16):
                pred = self._model_call(coords)
                if isinstance(pred, tuple):
                    pred = pred[0]
            pred = _to_fp32(pred)
            if pred.dim() > 1:
                pred = pred.squeeze(-1)
            loss = criterion(pred, tgt)
            loss.backward()
            if mp:
                model_unwrapped.sync_replicated_grads()
                model_unwrapped.clip_grad_norm_(max_grad_norm)
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=max_grad_norm)
            self.optimizer.step()
            scheduler.step()
            last_loss = float(loss.detach().item())

        if self.world_size > 1 and dist.is_available() and dist.is_initialized():
            loss_t = torch.tensor(last_loss, device=self.device, dtype=torch.float32)
            dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
            last_loss = float(loss_t.item())

        # Clear temporary pretrain optimizer so Tomography.reconstruct creates fresh state.
        self.remove_optimizer()

        # Evaluate fit quality on the full volume (collective across ranks).
        fit_vol = self.obj_view
        if fit_vol.ndim == 4 and fit_vol.shape[0] == 1:
            fit_vol = fit_vol[0]
        ref_vol = vol * float(scale)
        diff = fit_vol - ref_vol
        rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(ref_vol) + 1e-12))
        a = fit_vol.reshape(-1) - fit_vol.mean()
        b = ref_vol.reshape(-1) - ref_vol.mean()
        pearson = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        wall_s = _time.perf_counter() - t0
        stats = {
            "pretrain_wall_s": round(wall_s, 3),
            "pretrain_steps": int(num_steps),
            "pretrain_batch_size_per_rank": int(batch_size),
            "pretrain_scale": float(scale),
            "pretrain_final_loss": float(last_loss),
            "pretrain_rel_l2": round(rel_l2, 6),
            "pretrain_pearson_r": round(pearson, 6),
        }
        if has_so3 and r_init is not None:
            r_now = model_unwrapped.so3.as_matrix().detach()
            rel_trace = torch.einsum("tij,tij->t", r_init, r_now)
            angle_deg = torch.rad2deg(torch.acos(((rel_trace - 1.0) / 2.0).clamp(-1.0, 1.0)))
            stats["pretrain_so3_mean_deg"] = round(float(angle_deg.mean().item()), 3)
            stats["pretrain_so3_max_deg"] = round(float(angle_deg.max().item()), 3)
        return stats

    def to(self, device: str | torch.device):  # pyright: ignore[reportIncompatibleMethodOverride] -> better to do this device change
        if isinstance(device, str):
            device = torch.device(device)
        self._device = device
        if self.world_size == 1:
            self._model = self._model.to(device)
        elif not isinstance(self._model, torch.nn.parallel.DistributedDataParallel):
            self.distribute_model(self._model)
        self.reconnect_optimizer_to_parameters()


class ObjectTensorDecomp(ObjectINR):
    DEFAULT_CONSTRAINTS = ObjConstraintParams.ObjTensorDecompConstraints()

    def __init__(
        self,
        shape: tuple[int, int, int],
        device: str = "cpu",
        rng: np.random.Generator | int | None = None,
        model: nn.Module | None = None,
        plane_split: bool = False,
        t_shards: int | None = None,
        _token: object | None = None,
    ):
        super().__init__(
            shape=shape,
            device=device,
            rng=rng,
            _token=self._token,
        )
        self._pretrain_losses = []
        self._pretrain_lrs = []
        self.constraints: ObjConstraintParams.ObjTensorDecompConstraints = (
            self.DEFAULT_CONSTRAINTS.copy()
        )
        # Register the network submodule (important: real nn.Module attribute)
        if model is not None:
            self.setup_distributed(device=device)
            if plane_split:
                model = self._split_planes(model, t_shards)
            self._model = self.distribute_model(model)

    def _split_planes(self, model: nn.Module, t_shards: int | None) -> nn.Module:
        """This rank's ``KPlanesTILTEDShard`` of ``model`` (built identically on every rank)."""
        if not isinstance(model, KPlanesTILTED):
            raise TypeError(f"plane_split needs a KPlanesTILTED model, got {type(model).__name__}")
        return KPlanesTILTEDShard(model, self.global_rank, self.world_size, t_shards)

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        shape: tuple[int, int, int],
        device: str = "cpu",
        rng: np.random.Generator | int | None = None,
        plane_split: bool = False,
        t_shards: int | None = None,
    ):
        """Wrap ``model``. With ``plane_split`` each rank keeps one ``KPlanesTILTEDShard`` instead
        of a DDP replica: pass the same full model (same seed) on every rank, which all see the
        same ray batches (``Tomography`` handles the sampler, gradient sync and clipping)."""
        obj_model = cls(
            shape=shape,
            device=device,
            rng=rng,
            model=model,  # ✅ build/register in __init__
            plane_split=plane_split,
            t_shards=t_shards,
        )

        obj_model.setup_distributed(device=device)
        obj_model.to(device)
        return obj_model

    def sample_tv_tap_coords(self, coords: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Sample the finite-difference tap coordinates for the volume TV loss.

        Returns a (4*n, 3) tensor [base; base+h*ex; base+h*ey; base+h*ez] for n
        sampled base points, or None when tv_vol == 0.  The training loop
        concatenates this to all_coords so the TV taps are evaluated in the
        same model call as the main forward pass.
        """
        if self.constraints.tv_vol == 0:
            return None
        model = _unwrap(self.model)
        h = 2.0 / min(model.resolution)
        num_tv_samples = min(10_000, coords.shape[0])
        tv_indices = torch.randperm(coords.shape[0], device=coords.device)[:num_tv_samples]
        tv_coords = coords[tv_indices]  # (n, 3)
        ex = torch.zeros(3, device=tv_coords.device)
        ex[0] = h
        ey = torch.zeros(3, device=tv_coords.device)
        ey[1] = h
        ez = torch.zeros(3, device=tv_coords.device)
        ez[2] = h
        return torch.cat([tv_coords, tv_coords + ex, tv_coords + ey, tv_coords + ez], dim=0)

    # --- Constraints ---

    def apply_soft_constraints(self, ctx: ReconstructionContext) -> torch.Tensor:
        """Return the summed weighted soft-constraint loss for one training batch.

        Terms: plane/volume TV, density L1 ``sparsity`` on ``ctx.all_densities``, S3IM,
        TILTED group sparsity ``l21_plane`` and the ray ``distortion`` loss. Each enabled
        term is also written (detached) into ``ctx.soft_terms`` when the caller supplied
        that dict; the returned total does not depend on it.
        """
        soft_loss = torch.tensor(
            0.0, device=ctx.pred.device if ctx.pred is not None else self.device
        )
        if self.constraints.tv_vol > 0 or self.constraints.tv_plane > 0:
            assert ctx.coords is not None, "Coordinates must be provided for TV loss"
            assert ctx.pred is not None, "Prediction must be provided for TV loss"
            soft_loss += self.get_tv_loss(ctx)

        if self.constraints.sparsity > 0:  # NOTE: For the linter, I must make this :)
            assert ctx.all_densities is not None, (
                "All densities must be provided for sparsity loss"
            )
            sparsity_loss = self.constraints.sparsity * ctx.all_densities.abs().mean()
            record_soft_term(ctx, "sparsity", sparsity_loss)
            soft_loss += sparsity_loss

        if self.constraints.s3im_weight > 0:
            s3im_loss = self.get_s3im_loss(ctx)
            record_soft_term(ctx, "s3im", s3im_loss)
            soft_loss += s3im_loss

        if getattr(self.constraints, "l21_plane", 0.0) > 0:
            l21_loss = self.get_plane_l21_loss()
            record_soft_term(ctx, "l21_plane", l21_loss)
            soft_loss += l21_loss

        if getattr(self.constraints, "distortion", 0.0) > 0:
            distortion_loss = self.get_distortion_loss(ctx)
            record_soft_term(ctx, "distortion", distortion_loss)
            soft_loss += distortion_loss

        return soft_loss

    def get_plane_l21_loss(self) -> torch.Tensor:
        """Weighted TILTED group-sparsity (l2,1) penalty on the factor planes or lines.

        Port of TILTED ``FactoredGrid.l12_cost`` (Yi et al. 2023, arXiv 2308.15461, A.3):
        every grid level is a ``(G, C, H, W)`` plane tensor (KPlanes ``G = 3``,
        KPlanesTILTED ``G = 3T``) or a ``(G, C, L)`` line tensor (CPTilted ``G = 3T``),
        whose first axis indexes the groups. Each group contributes
        ``sqrt(mean(group**2) + 1e-12)`` and the penalty is the mean over all (level,
        group) pairs, times ``constraints.l21_plane``. The line form is the 1-D analogue
        that lets a two-phase run keep ``l21_plane`` in its CPTilted phase.
        """
        model = _unwrap(self.model)
        if is_model_parallel(model):
            return self.constraints.l21_plane * model.plane_l21()
        group_norms = []
        for grid in model.grids:
            if grid.dim() not in (3, 4):
                raise NotImplementedError(
                    "l21_plane needs plane grids (groups, C, H, W) or line grids "
                    f"(groups, C, L); {type(model).__name__} has a grid of shape "
                    f"{tuple(grid.shape)}."
                )
            flat = grid.reshape(grid.shape[0], -1)
            group_norms.append(torch.sqrt(flat.pow(2).mean(dim=1) + 1e-12))
        return self.constraints.l21_plane * torch.cat(group_norms).mean()

    # TV Losses

    def get_tv_loss(self, ctx: ReconstructionContext) -> torch.Tensor:
        """
        Gets the summed total variational loss for the tensor decomposition model.

        _get_plane_tv_loss: Total-variation across the planes (or CPTilted lines).
        _get_volume_tv_loss: Isotropic volume TV
        """
        assert ctx.coords is not None, "Coordinates must be provided for TV loss"
        assert ctx.pred is not None, "Prediction must be provided for TV loss"
        tv_loss = torch.tensor(0.0, device=ctx.pred.device)
        if self.constraints.tv_plane > 0:
            plane_tv_loss = self._get_plane_tv_loss()
            record_soft_term(ctx, "tv_plane", plane_tv_loss)
            tv_loss = tv_loss + plane_tv_loss
        if self.constraints.tv_vol > 0:
            volume_tv_loss = self.get_volume_tv_loss(
                ctx.coords, precomputed_tap_densities=ctx.tv_tap_densities
            )
            record_soft_term(ctx, "tv_vol", volume_tv_loss)
            tv_loss = tv_loss + volume_tv_loss
        return tv_loss

    def _get_plane_tv_loss(self) -> torch.Tensor:
        """Plane/line TV of the factor grids, times ``constraints.tv_plane``.

        ``constraints.tv_plane_norm`` selects:
        - ``"l2"`` (default): squared-difference TV ``mean(dH**2) + mean(dW**2)``.
        - ``"l1"``: isotropic Charbonnier L1-TV ``mean(sqrt(dH**2 + dW**2 + eps))``
          with zero-padded (Neumann) boundary differences.
        """
        model = _unwrap(self.model)
        norm = getattr(self.constraints, "tv_plane_norm", "l2")
        eps = float(getattr(self.constraints, "tv_plane_eps", 1e-8))
        if is_model_parallel(model):
            return self.constraints.tv_plane * model.plane_tv(norm=norm, eps=eps)
        is_tilted = model.tilted
        per_level = []

        for p in model.grids:
            if p.dim() == 3:
                if norm == "l2":
                    per_group = (p[:, :, 1:] - p[:, :, :-1]).pow(2).mean(dim=(1, 2))
                else:
                    per_group = torch.sqrt((p[:, :, 1:] - p[:, :, :-1]).pow(2) + eps).mean(dim=(1, 2))
            elif p.dim() == 4:
                if norm == "l2":
                    dh = (p[:, :, 1:, :] - p[:, :, :-1, :]).pow(2).mean(dim=(1, 2, 3))
                    dw = (p[:, :, :, 1:] - p[:, :, :, :-1]).pow(2).mean(dim=(1, 2, 3))
                    per_group = dh + dw
                else:
                    dh = torch.nn.functional.pad(p[:, :, 1:, :] - p[:, :, :-1, :], (0, 0, 0, 1))
                    dw = torch.nn.functional.pad(p[:, :, :, 1:] - p[:, :, :, :-1], (0, 1, 0, 0))
                    per_group = torch.sqrt(dh * dh + dw * dw + eps).mean(dim=(1, 2, 3))
            else:
                raise NotImplementedError(
                    f"tv_plane needs plane or line grids, got shape {tuple(p.shape)}."
                )

            if is_tilted:
                level_tv = per_group.view(model.T, 3).sum(dim=1).mean()
            else:
                level_tv = per_group.sum()

            per_level.append(level_tv)

        return self.constraints.tv_plane * torch.stack(per_level).sum()

    def get_volume_tv_loss(
        self,
        coords: torch.Tensor,
        precomputed_tap_densities: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Isotropic volume TV via finite differences. Same form as the autograd
        version (L1 of gradient L2-norm) but avoids double-backward, so it
        works for KPlanesTILTED, CPTilted, and anything else.

        When *precomputed_tap_densities* is provided (a (4N, C) tensor from the
        merged single-pass forward in the training loop), the model call is
        skipped entirely and the supplied values are used directly.  When absent
        the existing batched 4N-point fallback path runs unchanged.
        """
        model = _unwrap(self.model)
        h = 2.0 / min(model.resolution)

        if precomputed_tap_densities is not None:
            # (4N, C) tap densities from the merged single-pass forward in the
            # training loop; layout [base; +ex; +ey; +ez] per sample_tv_tap_coords.
            all_pred = precomputed_tap_densities
        else:
            num_tv_samples = min(10_000, coords.shape[0])
            tv_indices = torch.randperm(coords.shape[0], device=coords.device)[:num_tv_samples]
            tv_coords = coords[tv_indices]  # (N, 3)

            # Evaluate the base points and the three axis-shifted copies in a single
            # batched forward (4N points) instead of 4 sequential model calls.
            offsets = h * torch.eye(3, device=tv_coords.device, dtype=tv_coords.dtype)  # (3, 3)
            all_coords = torch.cat(
                [tv_coords, (tv_coords.unsqueeze(0) + offsets.unsqueeze(1)).reshape(-1, 3)]
            )  # (4N, 3)

            all_pred = model(all_coords)
            if isinstance(all_pred, tuple):
                all_pred = all_pred[0]

        if all_pred.dim() == 1:
            all_pred = all_pred.unsqueeze(-1)  # (4N, 1)

        n = all_pred.shape[0] // 4
        pred = all_pred[:n]  # (N, C)
        shifted_pred = all_pred[n:].view(3, n, -1)  # (3, N, C)

        grad_stack = (shifted_pred - pred.unsqueeze(0)) / h  # (3, N, C); axis0 = coord(0,1,2)=(x,y,z)

        aniso = getattr(self.constraints, "tv_vol_aniso", None)
        if aniso is not None:
            # Weight per coordinate direction (coord0=x, coord1=y, coord2=z). The missing
            # wedge lives in y/z, so set those weights high and x low to suppress streak
            # smear without over-smoothing the resolved in-plane (x) structure.
            w = torch.as_tensor(aniso, device=grad_stack.device, dtype=grad_stack.dtype).view(3, 1, 1)
            grad_stack = grad_stack * w

        grad_norm = torch.norm(grad_stack, dim=0)  # (N, C)

        return self.constraints.tv_vol * grad_norm.mean()

    def apply_hard_constraints(self, pred: torch.Tensor) -> torch.Tensor:
        """
        Apply hard constraints to the predicted values of the INR model.
        """

        if self.constraints.positivity:
            pred = torch.clamp(pred, min=0.0, max=None)
        if self.constraints.shrinkage:
            pred = torch.max(pred - self.constraints.shrinkage, torch.zeros_like(pred))

        return pred

    # --- Optimization Parameters ---
    @property
    def params(self) -> Generator[torch.nn.Parameter, None, None]:
        """
        Returns the optimization parameters, here we also check if PPLR is used and return the appropriate parameters.
        """

        return self.model.parameters()  # type: ignore[attr-defined]

    def get_optimization_parameters(self) -> "dict[str, list[torch.Tensor]]":
        """PPLR: per-key param groups (hyperparameters are baked by set_optimizer)."""
        model = _unwrap(self.model)
        return {key: list(model.get_params()[key]) for key in model.param_keys}

    def _normalize_optimizer_params(self, params):
        """ObjectTensorDecomp requires a dict matching model.param_keys."""
        if not isinstance(params, dict) or self._is_single_optimizer_dict(params):
            raise TypeError(
                f"ObjectTensorDecomp requires dict[str, OptimizerParamsType] keyed by "
                f"param_keys; got {type(params)}"
            )
        model = _unwrap(self.model)
        expected = set(model.param_keys)
        got = set(params.keys())
        if got != expected:
            raise ValueError(
                f"optimizer_params keys must match model.param_keys: "
                f"got {got}, expected {expected}"
            )
        return super()._normalize_optimizer_params(params)

    def pretrain(self) -> None:
        raise NotImplementedError(
            "Tensor decomposition pretraining is not usually required, and for TILTED there is a two-phase warmup approach."
        )


ObjectModelType = ObjectPixelated | ObjectINR | ObjectTensorDecomp
