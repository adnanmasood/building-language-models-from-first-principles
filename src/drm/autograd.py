"""Small, inspectable reverse-mode differentiation engines using Python/NumPy.

``backward`` resets gradients in the reachable graph before differentiating.
That choice avoids accidental accumulation when reusing a teaching graph.
TensorValue supports broadcast arithmetic, batched matmul, repeated embedding
indices, and a stable mean cross-entropy operation. No PyTorch autograd is used.
"""
import math
import numpy as np


def _topological(root):
    order, visited = [], set()
    def visit(node):
        if node not in visited:
            visited.add(node)
            for parent in node._parents:
                visit(parent)
            order.append(node)
    visit(root)
    return order


class ScalarValue:
    def __init__(self, data: float, _parents=(), label: str = ""):
        self.data, self.grad, self.label = float(data), 0.0, label
        self._parents, self._backward = tuple(_parents), lambda: None

    @staticmethod
    def wrap(value):
        return value if isinstance(value, ScalarValue) else ScalarValue(value)

    def __add__(self, other):
        other = self.wrap(other)
        out = ScalarValue(self.data + other.data, (self, other))
        def backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = backward
        return out

    def __mul__(self, other):
        other = self.wrap(other)
        out = ScalarValue(self.data * other.data, (self, other))
        def backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = backward
        return out

    def __pow__(self, exponent):
        if not isinstance(exponent, (float, int)):
            raise TypeError("the exponent must be a constant number")
        out = ScalarValue(self.data ** exponent, (self,))
        out._backward = lambda: setattr(self, "grad", self.grad +
                                        (0.0 if exponent == 0 else exponent * self.data ** (exponent - 1)) * out.grad)
        return out

    def exp(self):
        out = ScalarValue(math.exp(self.data), (self,))
        out._backward = lambda: setattr(self, "grad", self.grad + out.data * out.grad)
        return out

    def log(self):
        out = ScalarValue(math.log(self.data), (self,))
        out._backward = lambda: setattr(self, "grad", self.grad + out.grad / self.data)
        return out

    def tanh(self):
        out = ScalarValue(math.tanh(self.data), (self,))
        out._backward = lambda: setattr(self, "grad", self.grad + (1 - out.data ** 2) * out.grad)
        return out

    def relu(self):
        out = ScalarValue(max(0.0, self.data), (self,))
        out._backward = lambda: setattr(self, "grad", self.grad + (self.data > 0) * out.grad)
        return out

    def backward(self, gradient=1.0):
        order = _topological(self)
        for node in order:
            node.grad = 0.0
        self.grad = float(gradient)
        for node in reversed(order):
            node._backward()

    __radd__ = __add__
    __rmul__ = __mul__
    def __neg__(self): return self * -1
    def __sub__(self, other): return self + -self.wrap(other)
    def __rsub__(self, other): return self.wrap(other) + -self
    def __truediv__(self, other): return self * self.wrap(other) ** -1
    def __rtruediv__(self, other): return self.wrap(other) * self ** -1
    def __repr__(self): return f"ScalarValue(data={self.data}, grad={self.grad})"


def _unbroadcast(gradient, shape):
    """Sum all dimensions introduced by NumPy broadcasting."""
    while gradient.ndim > len(shape):
        gradient = gradient.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and gradient.shape[axis] != 1:
            gradient = gradient.sum(axis=axis, keepdims=True)
    return gradient.reshape(shape)


class TensorValue:
    def __init__(self, data, _parents=(), label: str = ""):
        self.data = np.array(data, dtype=np.float64, copy=True)
        self.grad = np.zeros_like(self.data)
        self.label, self._parents = label, tuple(_parents)
        self._backward = lambda: None

    @staticmethod
    def wrap(value):
        return value if isinstance(value, TensorValue) else TensorValue(value)

    @property
    def shape(self): return self.data.shape

    def __add__(self, other):
        other = self.wrap(other)
        out = TensorValue(self.data + other.data, (self, other))
        def backward():
            self.grad += _unbroadcast(out.grad, self.shape)
            other.grad += _unbroadcast(out.grad, other.shape)
        out._backward = backward
        return out

    def __mul__(self, other):
        other = self.wrap(other)
        out = TensorValue(self.data * other.data, (self, other))
        def backward():
            self.grad += _unbroadcast(out.grad * other.data, self.shape)
            other.grad += _unbroadcast(out.grad * self.data, other.shape)
        out._backward = backward
        return out

    def __pow__(self, exponent):
        if not isinstance(exponent, (float, int)):
            raise TypeError("the exponent must be a constant number")
        out = TensorValue(self.data ** exponent, (self,))
        def backward():
            derivative = np.zeros_like(self.data) if exponent == 0 else exponent * self.data ** (exponent - 1)
            self.grad += derivative * out.grad
        out._backward = backward
        return out

    def __matmul__(self, other):
        other = self.wrap(other)
        if self.data.ndim == 0 or other.data.ndim == 0:
            raise ValueError("matmul inputs must have at least one dimension")
        out = TensorValue(self.data @ other.data, (self, other))
        def backward():
            a1, b1 = self.data.ndim == 1, other.data.ndim == 1
            a = self.data[None, :] if a1 else self.data
            b = other.data[:, None] if b1 else other.data
            g = out.grad
            if a1 and b1:
                g = g.reshape(1, 1)
            elif a1:
                g = np.expand_dims(g, -2)
            elif b1:
                g = np.expand_dims(g, -1)
            ga = g @ np.swapaxes(b, -1, -2)
            gb = np.swapaxes(a, -1, -2) @ g
            if a1: ga = np.squeeze(ga, -2)
            if b1: gb = np.squeeze(gb, -1)
            self.grad += _unbroadcast(ga, self.shape)
            other.grad += _unbroadcast(gb, other.shape)
        out._backward = backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = TensorValue(self.data.sum(axis=axis, keepdims=keepdims), (self,))
        axes = tuple(range(self.data.ndim)) if axis is None else ((axis,) if isinstance(axis, int) else tuple(axis))
        axes = tuple(a % self.data.ndim for a in axes) if self.data.ndim else ()
        def backward():
            gradient = out.grad
            if not keepdims:
                for a in sorted(axes):
                    gradient = np.expand_dims(gradient, a)
            self.grad += np.broadcast_to(gradient, self.shape)
        out._backward = backward
        return out

    def mean(self, axis=None, keepdims=False):
        if axis is None:
            count = self.data.size
        else:
            axes = (axis,) if isinstance(axis, int) else axis
            count = math.prod(self.shape[a] for a in axes)
        return self.sum(axis=axis, keepdims=keepdims) / count

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = TensorValue(self.data.reshape(*shape), (self,))
        def backward(): self.grad.__iadd__(out.grad.reshape(self.shape))
        out._backward = backward
        return out

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        permutation = tuple(reversed(range(self.data.ndim))) if not axes else tuple(a % self.data.ndim for a in axes)
        out = TensorValue(self.data.transpose(permutation), (self,))
        def backward(): self.grad.__iadd__(out.grad.transpose(np.argsort(permutation)))
        out._backward = backward
        return out

    @property
    def T(self): return self.transpose()

    def __getitem__(self, indices):
        out = TensorValue(self.data[indices], (self,))
        def backward():
            # ``+=`` with advanced indices would lose repeated-index updates.
            np.add.at(self.grad, indices, out.grad)
        out._backward = backward
        return out

    def embedding(self, indices):
        if self.data.ndim != 2:
            raise ValueError("an embedding table must be two-dimensional")
        return self[np.asarray(indices, dtype=np.int64)]

    def tanh(self):
        out = TensorValue(np.tanh(self.data), (self,))
        def backward(): self.grad.__iadd__((1 - out.data ** 2) * out.grad)
        out._backward = backward
        return out

    def relu(self):
        out = TensorValue(np.maximum(self.data, 0), (self,))
        def backward(): self.grad.__iadd__((self.data > 0) * out.grad)
        out._backward = backward
        return out

    def exp(self):
        out = TensorValue(np.exp(self.data), (self,))
        def backward(): self.grad.__iadd__(out.data * out.grad)
        out._backward = backward
        return out

    def log(self):
        if (self.data <= 0).any():
            raise ValueError("log inputs must be positive")
        out = TensorValue(np.log(self.data), (self,))
        def backward(): self.grad.__iadd__(out.grad / self.data)
        out._backward = backward
        return out

    def softmax(self, axis=-1):
        shifted = self.data - self.data.max(axis=axis, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= probabilities.sum(axis=axis, keepdims=True)
        out = TensorValue(probabilities, (self,))
        def backward():
            self.grad += out.data * (out.grad - (out.grad * out.data).sum(axis=axis, keepdims=True))
        out._backward = backward
        return out

    def cross_entropy(self, targets):
        """Stable mean negative log likelihood over all non-vocabulary axes."""
        targets = np.asarray(targets)
        if targets.shape != self.shape[:-1] or not np.issubdtype(targets.dtype, np.integer):
            raise ValueError("integer targets must match every non-vocabulary dimension")
        flat = self.data.reshape(-1, self.shape[-1])
        indices = targets.reshape(-1)
        if len(indices) == 0 or (indices < 0).any() or (indices >= flat.shape[-1]).any():
            raise ValueError("invalid or empty targets")
        shifted = flat - flat.max(-1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(-1, keepdims=True)
        loss = (np.log(exp.sum(-1)) - shifted[np.arange(len(indices)), indices]).mean()
        out = TensorValue(loss, (self,))
        def backward():
            gradient = probs.copy()
            gradient[np.arange(len(indices)), indices] -= 1
            self.grad += (gradient / len(indices)).reshape(self.shape) * out.grad
        out._backward = backward
        return out

    def backward(self, gradient=None):
        if gradient is None:
            if self.data.size != 1:
                raise ValueError("non-scalar outputs require an explicit gradient")
            gradient = np.ones_like(self.data)
        gradient = np.asarray(gradient, dtype=np.float64)
        if gradient.shape != self.shape:
            raise ValueError("gradient shape must equal output shape")
        order = _topological(self)
        for node in order:
            node.grad = np.zeros_like(node.data)
        self.grad = gradient.copy()
        for node in reversed(order):
            node._backward()

    def zero_grad(self): self.grad.fill(0)
    __radd__ = __add__
    __rmul__ = __mul__
    def __neg__(self): return self * -1
    def __sub__(self, other): return self + -self.wrap(other)
    def __rsub__(self, other): return self.wrap(other) + -self
    def __truediv__(self, other): return self * self.wrap(other) ** -1
    def __rtruediv__(self, other): return self.wrap(other) * self ** -1
    def __repr__(self): return f"TensorValue(shape={self.shape}, data={self.data})"


def cross_entropy(logits: TensorValue, targets):
    return logits.cross_entropy(targets)
