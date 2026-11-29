"""Tests for DotDict utility class."""

import copy

import pytest

from porousmedialab.dotdict import DotDict


class TestDotDict:
    """Tests for DotDict dictionary with dot notation access."""

    def test_dot_notation_get(self):
        """Verify that attributes can be accessed via dot notation."""
        d = DotDict({'key': 'value', 'number': 42})
        assert d.key == 'value'
        assert d.number == 42

    def test_dot_notation_set(self):
        """Verify that attributes can be set via dot notation."""
        d = DotDict()
        d.key = 'value'
        d.number = 42
        assert d['key'] == 'value'
        assert d['number'] == 42

    def test_dot_notation_delete(self):
        """Verify that attributes can be deleted via dot notation."""
        d = DotDict({'key': 'value'})
        del d.key
        assert 'key' not in d

    def test_missing_key_returns_none(self):
        """Verify that accessing a missing key returns None (not KeyError)."""
        d = DotDict()
        assert d.nonexistent is None
        assert d._private is None

    @pytest.mark.parametrize('name', ['__deepcopy__', '__setstate__'])
    def test_missing_protocol_attribute_raises(self, name):
        d = DotDict()
        with pytest.raises(AttributeError):
            getattr(d, name)
        assert not hasattr(d, name)

    def test_deepcopy_preserves_type_and_copies_nested_values(self):
        original = DotDict({'a': [1, 2], 'nested': DotDict({'b': 3})})
        clone = copy.deepcopy(original)

        assert isinstance(clone, DotDict)
        assert isinstance(clone.nested, DotDict)
        assert clone == original
        assert clone is not original

        clone.a.append(4)
        clone.nested.b = 5
        assert original.a == [1, 2]
        assert original.nested.b == 3

    def test_nested_dotdict(self):
        """Verify that nested DotDicts work correctly."""
        d = DotDict()
        d.nested = DotDict({'inner': 'value'})
        assert d.nested.inner == 'value'

    def test_dict_methods_preserved(self):
        """Verify that standard dict methods still work."""
        d = DotDict({'a': 1, 'b': 2})
        assert set(d.keys()) == {'a', 'b'}
        assert set(d.values()) == {1, 2}
        assert set(d.items()) == {('a', 1), ('b', 2)}
        assert len(d) == 2
        d['__custom__'] = 'value'
        assert d['__custom__'] == 'value'

    def test_iteration(self):
        """Verify that iteration over DotDict works."""
        d = DotDict({'a': 1, 'b': 2, 'c': 3})
        keys = set(k for k in d)
        assert keys == {'a', 'b', 'c'}

    def test_update_method(self):
        """Verify that update method works correctly."""
        d = DotDict({'a': 1})
        d.update({'b': 2, 'c': 3})
        assert d.a == 1
        assert d.b == 2
        assert d.c == 3
