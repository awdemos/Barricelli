"""Tests for barricelli.core.history.HistoryBuffer."""

import numpy as np
import pytest

from barricelli.core.history import HistoryBuffer


class TestHistoryBuffer:
    def test_initialization_shape(self):
        buf = HistoryBuffer(time_steps=10, world_size=16)
        assert buf.shape == (10, 16)
        assert buf.time_step == 0
        assert buf.buffer.dtype == np.int64

    def test_initialization_dtype(self):
        buf = HistoryBuffer(time_steps=5, world_size=8, dtype=np.float32)
        assert buf.buffer.dtype == np.float32

    def test_initialize_sets_state(self):
        buf = HistoryBuffer(time_steps=10, world_size=16)
        state = np.arange(16)
        buf.initialize(state)
        assert buf.time_step == 0
        np.testing.assert_array_equal(buf.current(), state)
        np.testing.assert_array_equal(buf.buffer[0], state)

    def test_initialize_resets_time_step(self):
        buf = HistoryBuffer(time_steps=10, world_size=16)
        buf.initialize(np.zeros(16))
        buf.append(np.ones(16))
        assert buf.time_step == 1
        buf.initialize(np.full(16, 2))
        assert buf.time_step == 0
        np.testing.assert_array_equal(buf.current(), np.full(16, 2))

    def test_append_advances_time_step(self):
        buf = HistoryBuffer(time_steps=10, world_size=16)
        buf.initialize(np.zeros(16))
        state = np.ones(16)
        buf.append(state)
        assert buf.time_step == 1
        np.testing.assert_array_equal(buf.current(), state)

    def test_append_triggers_resize(self):
        buf = HistoryBuffer(time_steps=2, world_size=16)
        buf.initialize(np.zeros(16))
        buf.append(np.ones(16))
        buf.append(np.full(16, 2))
        # Should have resized from 2 to 4 rows
        assert buf.shape[0] == 4
        assert buf.time_step == 2

    def test_append_multiple_resize(self):
        buf = HistoryBuffer(time_steps=2, world_size=8)
        buf.initialize(np.zeros(8))
        for i in range(5):
            buf.append(np.full(8, i + 1))
        assert buf.shape[0] >= 6
        assert buf.time_step == 5

    def test_current_returns_correct_state(self):
        buf = HistoryBuffer(time_steps=10, world_size=16)
        state0 = np.arange(16)
        state1 = np.arange(16, 32)
        buf.initialize(state0)
        buf.append(state1)
        np.testing.assert_array_equal(buf.current(), state1)
        np.testing.assert_array_equal(buf.buffer[0], state0)

    def test_getitem(self):
        buf = HistoryBuffer(time_steps=10, world_size=16)
        state0 = np.arange(16)
        state1 = np.arange(16, 32)
        buf.initialize(state0)
        buf.append(state1)
        np.testing.assert_array_equal(buf[0], state0)
        np.testing.assert_array_equal(buf[1], state1)


    def test_buffer_property_is_numpy_array(self):
        buf = HistoryBuffer(time_steps=10, world_size=16)
        assert isinstance(buf.buffer, np.ndarray)

    def test_buffer_is_view_or_same_array(self):
        buf = HistoryBuffer(time_steps=10, world_size=16)
        assert buf.buffer is buf.buffer  # identity

    def test_repr(self):
        buf = HistoryBuffer(time_steps=10, world_size=16)
        r = repr(buf)
        assert "HistoryBuffer" in r
        assert "shape=(10, 16)" in r
        assert "time_step=0" in r
