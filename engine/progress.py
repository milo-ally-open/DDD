"""Compact, terminal-width-aware progress output for training and validation."""

import os
import shutil
import sys

from tqdm import tqdm


_BAR_FORMAT = "{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} {remaining} {rate_fmt}{postfix}"
_COMPACT_BAR_FORMAT = "{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} {rate_fmt}{postfix}"
_MIN_BAR_WIDTH = 12
_COMPACT_TERMINAL_WIDTH = 110


def _terminal_width(fallback=120):
    """Measure tqdm's output stream, then fall back to the process console size."""
    if sys.stderr.isatty():
        try:
            columns = os.get_terminal_size(sys.stderr.fileno()).columns
            if columns > 0:
                return columns
        except (OSError, ValueError):
            pass
    try:
        return shutil.get_terminal_size(fallback=(fallback, 24)).columns
    except OSError:
        return fallback


def make_progress(iterable, total, desc, progress_width=24):
    """Create a terminal-width-aware bar, switching to a compact layout when narrow."""
    is_terminal = sys.stderr.isatty()
    fallback_width = max(int(progress_width) * 5, 80)
    terminal_width = _terminal_width(fallback_width)
    compact = terminal_width < _COMPACT_TERMINAL_WIDTH
    progress = tqdm(
        iterable,
        total=total,
        desc=desc,
        ncols=None if is_terminal else terminal_width,
        dynamic_ncols=is_terminal,
        mininterval=0.2,
        bar_format=_COMPACT_BAR_FORMAT if compact else _BAR_FORMAT,
    )
    # The postfix formatter needs to reserve the same fixed fields as this bar.
    progress._hifunet_compact = compact
    return progress


def _postfix_budget(desc, total, progress_width=24, compact=False):
    """Fit metrics to the current line while preserving a readable progress bar."""
    # Leave the final terminal cell unused to avoid wrapping on terminals that
    # treat a write in the last column as an immediate line wrap.
    width = max(
        _terminal_width(max(int(progress_width) * 5, 80)) - 1,
        1,
    )
    digits = len(str(max(int(total), 1)))
    # Description, percent, separators, counters, and a minimum-width bar.
    # tqdm adds ", " before a non-empty set_postfix_str() value.
    fixed_width = len(str(desc)) + 1 + 4 + 1 + _MIN_BAR_WIDTH + 1
    fixed_width += 2 * digits + 1
    if compact:
        # Compact layout keeps throughput but omits ETA/elapsed fields.
        fixed_width += 1 + 10 + 2
    else:
        # Reserve worst-case space for remaining time and throughput so metrics
        # never push the ETA/rate beyond the terminal edge.
        fixed_width += 1 + 10 + 1 + 10 + 2
    return max(0, width - fixed_width)


def _fit_required_fields(values, budget):
    fields = (("L", values[0]), ("B", values[1]), ("C", values[2]), ("FI", values[3]))
    for precision in (2, 1, 0):
        formatted = []
        for _, value in fields:
            value_text = f"{value:.{precision}f}"
            if value_text.startswith("0."):
                value_text = value_text[1:]
            elif value_text.startswith("-0."):
                value_text = "-" + value_text[2:]
            formatted.append(value_text)
        candidate = " ".join(
            f"{name}={value}" for (name, _), value in zip(fields, formatted)
        )
        if len(candidate) <= budget:
            return candidate

    # If the terminal is exceptionally narrow, keep as many leading metrics as
    # fit and reduce precision before allowing any terminal-side truncation.
    result = []
    for name, value in fields:
        field = f"{name}={value:.0f}"
        candidate = " ".join((*result, field))
        if len(candidate) <= budget:
            result.append(field)
        elif result:
            break
        else:
            # Preserve at least total loss when only one metric can fit.
            fallback = f"L={values[0]:.1f}"
            return fallback if len(fallback) <= budget else ""
    return " ".join(result)


def training_postfix(
    desc,
    total,
    running_total,
    box,
    classification,
    fatigue_index,
    eye,
    mouth,
    learning_rate,
    memory,
    positives,
    progress_width=24,
    compact=False,
):
    """Format running loss components, adding secondary values only if they fit."""
    budget = _postfix_budget(desc, total, progress_width, compact=compact)
    required_values = (running_total, box, classification, fatigue_index)
    result = _fit_required_fields(required_values, budget)
    remaining = budget - len(result)
    optional = (
        ("eye", f"E={eye:.2f}"),
        ("mouth", f"M={mouth:.2f}"),
        ("lr", f"lr={learning_rate:.0e}"),
        ("mem", f"mem={memory}"),
        ("positive", f"pos={positives}"),
    )
    for _, field in optional:
        extra_length = len(field) + (1 if result else 0)
        if extra_length <= remaining:
            result = f"{result} {field}" if result else field
            remaining -= extra_length
    return result


def validation_postfix(
    desc,
    total,
    loss,
    detections_per_image,
    memory,
    progress_width=24,
    compact=False,
):
    """Format validation status without allowing optional fields to clip the bar."""
    budget = _postfix_budget(desc, total, progress_width, compact=compact)
    fields = (f"L={loss:.3f}", f"det={detections_per_image:.1f}/img")
    result = " ".join(fields)
    if len(result) <= budget and len(result) + len(f" mem={memory}") + 1 <= budget:
        result += f" mem={memory}"
    elif len(result) > budget:
        result = " ".join((f"L={loss:.2f}", f"det={detections_per_image:.0f}"))
        if len(result) > budget:
            result = f"L={loss:.1f}" if len(f"L={loss:.1f}") <= budget else ""
    return result


def update_postfix(progress, value):
    """Write an already width-fitted postfix without forcing an extra redraw."""
    progress.set_postfix_str(value, refresh=False)
