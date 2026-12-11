"""Optimizer classes for CTFM framework."""

from typing import Any

from torch.optim import SGD as TorchSGD
from torch.optim import Adadelta as TorchAdadelta
from torch.optim import Adagrad as TorchAdagrad
from torch.optim import Adam as TorchAdam
from torch.optim import Adamax as TorchAdamax
from torch.optim import AdamW as TorchAdamW
from torch.optim import RMSprop as TorchRMSprop

from ctfm.type_aliases import CTFMEnum

__all__ = ["Adadelta", "Adagrad", "Adam", "Adamax", "AdamW", "Optimizer", "OptimizerType", "RMSprop", "SGD"]


class OptimizerType(CTFMEnum):
    """Optimizer type."""

    ADADELTA = "adadelta"
    ADAGRAD = "adagrad"
    ADAM = "adam"
    ADAMW = "adamw"
    ADAMAX = "adamax"
    RMSPROP = "rmsprop"
    SGD = "sgd"


class Optimizer:

    def __str__(self) -> str:
        """Return a string representation of the optimizer.

        Returns:
            A string representation of the optimizer.
        """
        fields = dict(self.__dict__.items())
        if "kwargs" in fields:
            fields.pop("kwargs")
        fields_str = tuple(sorted({"{}={}".format(k, v) for k, v in fields.items()}))
        return self.__class__.__name__ + str(fields_str).replace("'", "")

    def __repr__(self) -> str:
        """Return a string representation of the optimizer.

        Same as :meth:`__str__`.

        Returns:
            A string representation of the optimizer.
        """
        return self.__str__()

    def get_hyperparameters(self) -> dict[str, Any]:
        """Return a dictionary representation of the optimizer.

        Returns:
            A dictionary representation of the optimizer.
        """
        fields = dict(self.__dict__.items())
        if "kwargs" in fields:
            fields.pop("kwargs")
        return fields


class Adadelta(Optimizer):
    """Adadelta optimizer wrapper.

    Args:
        learning_rate: The learning rate.
        weight_decay: The weight decay. Default is ``0.0``.
        rho: The :math:`\\rho` parameter. Default is ``0.9``.
        eps: The :math:`\\epsilon` parameter. Default is ``1e-6``.
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self, learning_rate: float, weight_decay: float = 0.0, rho: float = 0.9, eps: float = 1e-6, **kwargs: Any
    ) -> None:
        """Initialize the Adadelta optimizer.

        Args:
            learning_rate: The learning rate.
            weight_decay: The weight decay. Default is ``0.0``.
            rho: The :math:`\\rho` parameter. Default is ``0.9``.
            eps: The :math:`\\epsilon` parameter. Default is ``1e-6``.
            **kwargs: Additional keyword arguments.
        """
        super().__init__()
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.rho = rho
        self.eps = eps
        self.kwargs = kwargs

    def __call__(self, params: Any) -> TorchAdadelta:
        """Return the Adadelta optimizer.

        Args:
            params: The parameters to optimize.

        Returns:
            The Adadelta optimizer initialized with the given parameters.
        """
        return TorchAdadelta(
            params, lr=self.learning_rate, weight_decay=self.weight_decay, rho=self.rho, eps=self.eps, **self.kwargs
        )


class Adagrad(Optimizer):
    """Adagrad optimizer wrapper.

    Args:
        learning_rate: The learning rate.
        weight_decay: The weight decay. Default is ``0.0``.
        lr_decay: The :math:`\\eta` parameter. Default is ``0.0``.
        eps: The :math:`\\epsilon` parameter. Default is ``1e-10``.
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self, learning_rate: float, weight_decay: float = 0.0, lr_decay: float = 0.0, eps: float = 1e-10, **kwargs: Any
    ) -> None:
        """Initialize the Adagrad optimizer.

        Args:
            learning_rate: The learning rate.
            weight_decay: The weight decay. Default is ``0.0``.
            lr_decay: The :math:`\\eta` parameter. Default is ``0.0``.
            eps: The :math:`\\epsilon` parameter. Default is ``1e-10``.
            **kwargs: Additional keyword arguments.
        """
        super().__init__()
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.lr_decay = lr_decay
        self.eps = eps
        self.kwargs = kwargs

    def __call__(self, params):
        """Return the Adagrad optimizer.

        Args:
            params: The parameters to optimize.

        Returns:
            The Adagrad optimizer initialized with the given parameters.
        """
        return TorchAdagrad(
            params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            lr_decay=self.lr_decay,
            eps=self.eps,
            **self.kwargs,
        )


class Adam(Optimizer):
    """Adam optimizer wrapper.

    Args:
        learning_rate: The learning rate.
        weight_decay: The weight decay. Default is ``0.0``.
        betas: The :math:`\\beta_1` and :math:`\\beta_2` parameters.
        eps: The :math:`\\epsilon` parameter. Default is ``1e-8``.
        amsgrad: Whether to use AMSGrad. Default is ``False``.
        foreach: whether foreach implementation of optimizer is used. Default is ``None``.
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        learning_rate: float,
        weight_decay: float = 0.0,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        amsgrad: bool = False,
        foreach: bool | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the Adam optimizer.

        Args:
            learning_rate: The learning rate.
            weight_decay: The weight decay. Default is ``0.0``.
            betas: The :math:`\\beta_1` and :math:`\\beta_2` parameters.
            eps: The :math:`\\epsilon` parameter. Default is ``1e-8``.
            amsgrad: Whether to use AMSGrad. Default is ``False``.
            **kwargs: Additional keyword arguments.
        """
        super().__init__()
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.betas = betas
        self.eps = eps
        self.amsgrad = amsgrad
        self.foreach = foreach
        self.kwargs = kwargs

    def __call__(self, params):
        """Return the Adam optimizer.

        Args:
            params: The parameters to optimize.

        Returns:
            The Adam optimizer initialized with the given parameters.
        """
        return TorchAdam(
            params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=self.betas,
            eps=self.eps,
            amsgrad=self.amsgrad,
            foreach=self.foreach,
            **self.kwargs,
        )


class AdamW(Optimizer):
    """AdamW optimizer wrapper.

    Args:
        learning_rate: The learning rate.
        weight_decay: The weight decay. Default is ``0.0``.
        betas: The :math:`\\beta_1` and :math:`\\beta_2` parameters. Default is ``(0.9, 0.999)``.
        eps: The :math:`\\epsilon` parameter. Default is ``1e-8``.
        amsgrad: Whether to use AMSGrad. Default is ``False``.
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        learning_rate: float,
        weight_decay: float = 0.0,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        amsgrad: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the AdamW optimizer.

        Args:
            learning_rate: The learning rate.
            weight_decay: The weight decay. Default is ``0.0``.
            betas: The :math:`\\beta_1` and :math:`\\beta_2` parameters. Default is ``(0.9, 0.999)``.
            eps: The :math:`\\epsilon` parameter. Default is ``1e-8``.
            amsgrad: Whether to use AMSGrad. Default is ``False``.
            **kwargs: Additional keyword arguments.
        """
        super().__init__()
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.betas = betas
        self.eps = eps
        self.amsgrad = amsgrad
        self.kwargs = kwargs

    def __call__(self, params):
        """Return the AdamW optimizer.

        Args:
            params: The parameters to optimize.

        Returns:
            The AdamW optimizer initialized with the given parameters.
        """
        return TorchAdamW(
            params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=self.betas,
            eps=self.eps,
            amsgrad=self.amsgrad,
            **self.kwargs,
        )


class Adamax(Optimizer):
    """Adamax optimizer wrapper.

    Args:
        learning_rate: The learning rate.
        weight_decay: The weight decay. Default is ``0.0``.
        betas: The :math:`\\beta_1` and :math:`\\beta_2` parameters. Default is ``(0.9, 0.999)``.
        eps: The :math:`\\epsilon` parameter. Default is ``1e-8``.
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        learning_rate: float,
        weight_decay: float = 0.0,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        **kwargs: Any,
    ) -> None:
        """Initialize the Adamax optimizer.

        Args:
            learning_rate: The learning rate.
            weight_decay: The weight decay. Default is ``0.0``.
            betas: The :math:`\\beta_1` and :math:`\\beta_2` parameters. Default is ``(0.9, 0.999)``.
            eps: The :math:`\\epsilon` parameter. Default is ``1e-8``.
            **kwargs: Additional keyword arguments.
        """
        super().__init__()
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.betas = betas
        self.eps = eps
        self.kwargs = kwargs

    def __call__(self, params):
        """Return the Adamax optimizer.

        Args:
            params: The parameters to optimize.

        Returns:
            The Adamax optimizer initialized with the given parameters.
        """
        return TorchAdamax(
            params, lr=self.learning_rate, weight_decay=self.weight_decay, betas=self.betas, eps=self.eps, **self.kwargs
        )


class RMSprop(Optimizer):
    """RMSprop optimizer wrapper.

    Args:
        learning_rate: The learning rate.
        weight_decay: The weight decay. Default is ``0.0``.
        alpha: The :math:`\\alpha` parameter. Default is ``0.99``.
        eps: The :math:`\\epsilon` parameter. Default is ``1e-8``.
        momentum: The :math:`\\mu` parameter. Default is ``0.0``.
        centered: Whether to use centered RMSprop. Default is ``False``.
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        learning_rate: float,
        weight_decay: float = 0.0,
        alpha: float = 0.99,
        eps: float = 1e-8,
        momentum: float = 0.0,
        centered: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the RMSprop optimizer.

        Args:
            learning_rate: The learning rate.
            weight_decay: The weight decay. Default is ``0.0``.
            alpha: The :math:`\\alpha` parameter. Default is ``0.99``.
            eps: The :math:`\\epsilon` parameter.
            momentum: The :math:`\\mu` parameter. Default is ``0.0``.
            centered: Whether to use centered RMSprop. Default is ``False``.
            **kwargs: Additional keyword arguments.
        """
        super().__init__()
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.alpha = alpha
        self.eps = eps
        self.momentum = momentum
        self.centered = centered
        self.kwargs = kwargs

    def __call__(self, params):
        """Return the RMSprop optimizer.

        Args:
            params: The parameters to optimize.

        Returns:
            The RMSprop optimizer initialized with the given parameters.
        """
        return TorchRMSprop(
            params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            alpha=self.alpha,
            eps=self.eps,
            momentum=self.momentum,
            centered=self.centered,
            **self.kwargs,
        )


class SGD(Optimizer):
    """SGD optimizer wrapper.

    Args:
        learning_rate: The learning rate.
        weight_decay: The weight decay. Default is ``0.0``.
        momentum: The :math:`\\mu` parameter. Default is ``0.0``.
        dampening: The :math:`\\delta` parameter. Default is ``0.0``.
        nesterov: Whether to use Nesterov momentum. Default is ``False``.
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        learning_rate: float,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        dampening: float = 0.0,
        nesterov: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the SGD optimizer.

        Args:
            learning_rate: The learning rate.
            weight_decay: The weight decay. Default is ``0.0``.
            momentum: The :math:`\\mu` parameter. Default is ``0.0``.
            dampening: The :math:`\\delta` parameter. Default is ``0.0``.
            nesterov: Whether to use Nesterov momentum. Default is ``False``.
            **kwargs: Additional keyword arguments.
        """
        super().__init__()
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.dampening = dampening
        self.nesterov = nesterov
        self.kwargs = kwargs

    def __call__(self, params):
        """Return the SGD optimizer.

        Args:
            params: The parameters to optimize.

        Returns:
            The SGD optimizer initialized with the given parameters.
        """
        return TorchSGD(
            params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            momentum=self.momentum,
            dampening=self.dampening,
            nesterov=self.nesterov,
            **self.kwargs,
        )
