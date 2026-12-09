"""GPU request objects of the Modal client (local stand-in): the request is recorded, the local card is used."""


class _Gpu:
    def __init__(self, count=1, **kw):
        self.count, self.kw = count, kw

    def __repr__(self):
        return f"{type(self).__name__}(count={self.count})"


class T4(_Gpu): pass          # noqa: E701
class L4(_Gpu): pass          # noqa: E701
class A10G(_Gpu): pass        # noqa: E701
class A100(_Gpu): pass        # noqa: E701
class L40S(_Gpu): pass        # noqa: E701
class H100(_Gpu): pass        # noqa: E701
class Any(_Gpu): pass         # noqa: E701
