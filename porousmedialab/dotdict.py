class DotDict(dict):
    """dot.notation access to dictionary attributes"""
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

    def __getattr__(self, name):
        # Python 3.10's copy protocol calls __getstate__ if lookup succeeds.
        if name.startswith('__') and name.endswith('__'):
            raise AttributeError(name)
        return dict.get(self, name)
