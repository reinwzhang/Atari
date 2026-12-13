#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Loss functions for Deep Q-Networks (TF2 / Keras 3 compatible)."""

from __future__ import annotations

import tensorflow as tf


def huber_loss(y_true, y_pred, max_grad: float = 1.0):
    """Calculate the exact elementwise Huber loss.

    For error ``a = |y_true - y_pred|`` and threshold ``delta = max_grad``:
      - ``0.5 * a^2`` when ``a <= delta``
      - ``delta * (a - 0.5 * delta)`` when ``a > delta``
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    delta = tf.cast(max_grad, tf.float32)
    abs_err = tf.abs(y_true - y_pred)
    quadratic = tf.minimum(abs_err, delta)
    linear = abs_err - quadratic
    return 0.5 * tf.square(quadratic) + delta * linear


def pseudo_huber_loss(y_true, y_pred, max_grad: float = 1.0):
    """Smooth Pseudo-Huber loss (matches the 2018 implementation formula)."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    delta_sq = tf.cast(max_grad * max_grad, tf.float32)
    diff = y_true - y_pred
    return delta_sq * (tf.sqrt(1.0 + tf.square(diff) / delta_sq) - 1.0)


def mean_huber_loss(y_true, y_pred, max_grad: float = 1.0):
    """Return the scalar mean Huber loss over all elements."""
    return tf.reduce_mean(huber_loss(y_true, y_pred, max_grad=max_grad))